//! The HTTP transport: any [`HttpClientExt`] sends [`Encoded`] requests and
//! delivers their replies as [`WireFrame`]s. It owns every HTTP concern:
//! headers, framing, status and content-type checks, and request ids.

use std::collections::VecDeque;
use std::pin::Pin;
use std::task::{Context, Poll, ready};

use futures::StreamExt;

use super::{Exchange, Opened, Opening, Transport};
use crate::error::ProviderError;
use crate::http_client::framing::{Framer, Framing};
use crate::http_client::{self, HttpClientExt, RequestBody};
use crate::wasm_compat::{WasmCompatSend, WasmCompatSync};
use crate::wire::{Body, Encoded, Mode, Wire, WireFrame};

/// Request extension carrying an incremental byte limit on the response body
/// (both unary and streamed).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MaxResponseBytes(pub(crate) usize);

impl<W, H> Transport<W> for H
where
    W: Wire<Payload = Encoded, Frame = WireFrame>,
    H: HttpClientExt + Clone + WasmCompatSend + WasmCompatSync + 'static,
{
    fn send(&self, payload: Encoded, exchange: Exchange) -> Opening<WireFrame> {
        let Encoded {
            mut request,
            framing,
            request_id_header,
            relaxed_content_type,
            scrub_error_body,
        } = payload;
        let Exchange { mode, extensions } = exchange;
        request.extensions_mut().extend(extensions);
        // A whole reply has nothing to stream: it is read as a unary one is,
        // so its document is a fact of the reply in both modes.
        let streamed = framing.framer().filter(|_| mode == Mode::Streaming);
        // How the reply is read, for a transport that records it.
        let read = if streamed.is_some() {
            Mode::Streaming
        } else {
            Mode::Unary
        };
        request.extensions_mut().insert(read);
        if streamed.is_some() && matches!(request.body(), Body::Multipart(_)) {
            return Opening::failed(ProviderError::request(
                "a multipart request cannot open a streamed reply",
            ));
        }
        let max_response_bytes = request
            .extensions()
            .get::<MaxResponseBytes>()
            .map(|limit| limit.0);
        accept_header(&mut request, framing);
        let exchange = HttpExchange {
            framing,
            request_id_header,
            relaxed_content_type,
            scrub_error_body,
            path: request.uri().path().to_owned(),
            max_response_bytes,
        };
        let http = self.clone();
        Opening::new(async move { Ok(exchange.exchange(&http, request, streamed).await) })
    }
}

/// What one request's exchange needs besides the client.
struct HttpExchange {
    framing: Framing,
    request_id_header: Option<&'static str>,
    relaxed_content_type: bool,
    scrub_error_body: bool,
    path: String,
    max_response_bytes: Option<usize>,
}

impl HttpExchange {
    /// Send `request` and frame its reply: as it arrives through `streamed`,
    /// or read whole. A non-success reply and one that is not the event
    /// stream an SSE wire asked for fail it, the same way in both modes.
    async fn exchange<H: HttpClientExt>(
        self,
        http: &H,
        request: http::Request<Body>,
        streamed: Option<Framer>,
    ) -> Opened<WireFrame> {
        let (parts, body) = request.into_parts();
        let body = match body {
            Body::Bytes(bytes) => RequestBody::Bytes(bytes.into()),
            Body::Multipart(form) => RequestBody::Multipart(form),
        };
        let response = match http.send(http::Request::from_parts(parts, body)).await {
            Ok(response) => response,
            // A middleware hook may refuse a reply with its status and headers.
            Err(error) => {
                let request_id = error
                    .non_success_headers()
                    .and_then(|headers| request_id_from(headers, self.request_id_header));
                let error = self.classify_http_error(error, request_id);
                return self.failed(error, None);
            }
        };
        let request_id = request_id_from(response.headers(), self.request_id_header);
        let response = if !response.status().is_success()
            && let Some(limit) = self.max_response_bytes
        {
            let (parts, body) = response.into_parts();
            let read = http_client::read_bounded(body, limit).await;
            if read.truncated {
                let failed = self.failed(
                    ProviderError::TooLarge { limit },
                    (!self.scrub_error_body).then_some(request_id).flatten(),
                );
                return if self.scrub_error_body {
                    failed
                } else {
                    failed.with_http(parts.status, parts.headers)
                };
            }
            let text = match read.failure {
                Some(_) if read.bytes.is_empty() => String::new(),
                _ => {
                    const MAX_ERROR_BODY: usize = 64 * 1024;
                    let bytes = read
                        .bytes
                        .strip_prefix(b"\xef\xbb\xbf")
                        .unwrap_or(&read.bytes);
                    let capped = bytes.get(..MAX_ERROR_BODY).unwrap_or(bytes);
                    let mut out = String::from_utf8_lossy(capped).into_owned();
                    if bytes.len() > MAX_ERROR_BODY {
                        out.push_str("\n[Response body truncated after 64 KiB]");
                    }
                    out
                }
            };
            let error = http_client::Error::non_success_with_details(
                parts.status,
                parts.headers,
                text,
            );
            let error = self.classify_http_error(error, request_id);
            return self.failed(error, None);
        } else {
            match http_client::reject_non_success(response).await {
                Ok(response) => response,
                // The error carries the id, so the reply does not report it twice.
                Err(error) => {
                    let error = self.classify_http_error(error, request_id);
                    return self.failed(error, None);
                }
            }
        };
        let (parts, body) = response.into_parts();
        // The status said success, but an SSE framer over a body that is not
        // an event stream yields no frames at all, which would fold to a
        // contentless success. The reply the provider actually sent is the
        // error.
        if let Some(rejected) =
            wrong_content_type(&parts.headers, self.framing, self.relaxed_content_type)
        {
            let error = self.classify_http_error(rejected, None);
            let failed = self.failed(
                error,
                (!self.scrub_error_body).then_some(request_id).flatten(),
            );
            return if self.scrub_error_body {
                failed
            } else {
                failed.with_http(parts.status, parts.headers)
            };
        }
        let opened = match streamed {
            Some(framer) => Opened::new(Framed {
                body: Some(body),
                framer,
                ready: VecDeque::new(),
                max_bytes: self.max_response_bytes,
                bytes_read: 0,
            }),
            None => match self.max_response_bytes {
                Some(limit) => {
                    let read = http_client::read_bounded(body, limit).await;
                    if read.truncated {
                        let failed = self.failed(
                            ProviderError::TooLarge { limit },
                            (!self.scrub_error_body).then_some(request_id).flatten(),
                        );
                        return if self.scrub_error_body {
                            failed
                        } else {
                            failed.with_http(parts.status, parts.headers)
                        };
                    }
                    if let Some(error) = read.failure {
                        let error = self.classify_http_error(error, None);
                        return self.failed(
                            error,
                            (!self.scrub_error_body).then_some(request_id).flatten(),
                        );
                    }
                    self.whole(&read.bytes)
                }
                None => match http_client::read_all(body).await {
                    Ok(body) => self.whole(&body),
                    Err(error) => {
                        let error = self.classify_http_error(error, None);
                        return self.failed(
                            error,
                            (!self.scrub_error_body).then_some(request_id).flatten(),
                        );
                    }
                },
            },
        };
        opened
            .with_request_id(request_id)
            .with_http(parts.status, parts.headers)
            .with_route(self.path)
    }

    fn classify_http_error(
        &self,
        error: http_client::Error,
        request_id: Option<String>,
    ) -> ProviderError {
        let mut classified = ProviderError::from_transport_error(error);
        if !self.scrub_error_body {
            return classified.with_provider_request_id(request_id);
        }
        let class = classified.failure_class();
        let now = std::time::UNIX_EPOCH
            + web_time::SystemTime::now()
                .duration_since(web_time::UNIX_EPOCH)
                .unwrap_or_default();
        let retry_after_hint = classified.report().retry_after(now);
        match classified {
            ProviderError::ProviderResponse(ref mut response) => {
                response.scrubbed_class = Some(class);
                response.retry_after_hint =
                    crate::provider_response::CompactRetryAfter::from_duration(retry_after_hint);
                response.transient = Some(class.is_transient());
                response.refusal = matches!(class, crate::error::FailureClass::Refusal);
                response.headers = None;
                response.provider_request_id = None;
                response.code = None;
                response.body = match response.status {
                    Some(code) => format!("HTTP {} ({class})", code.as_u16()),
                    None => format!("provider error ({class})"),
                };
                classified
            }
            other => {
                let detail = format!("HTTP transport error ({})", other.failure_class());
                let scrubbed = if other.failure_class().is_transient() {
                    http_client::Error::transient(detail)
                } else {
                    http_client::Error::permanent(detail)
                };
                ProviderError::Http(scrubbed.into())
            }
        }
    }

    fn failed(&self, error: ProviderError, request_id: Option<String>) -> Opened<WireFrame> {
        Opened::failed(error)
            .with_request_id(request_id)
            .with_route(self.path.clone())
    }

    /// A whole reply, framed the way a stream is framed: a wire whose unary
    /// reply is an event stream would otherwise hand its decoder a document
    /// it cannot parse.
    fn whole(&self, body: &[u8]) -> Opened<WireFrame> {
        let document = serde_json::from_slice(body).ok();
        let mut frames = self.framing.split(body);
        let mut opened = match frames.pop() {
            // The one frame of a whole reply is held inline.
            Some(frame) if frames.is_empty() => Opened::once(Ok(frame)),
            last => Opened::new(futures::stream::iter(
                frames.into_iter().chain(last).map(Ok),
            )),
        };
        opened.meta.document = document;
        opened
    }
}

/// A streamed reply's frames, split from its body as it arrives. A chunk is
/// read only once the frames of the one before were taken.
struct Framed {
    /// `None` once the body ended or a frame failed.
    body: Option<http_client::BoxedStream>,
    framer: Framer,
    ready: VecDeque<Result<WireFrame, ProviderError>>,
    max_bytes: Option<usize>,
    bytes_read: usize,
}

impl futures::Stream for Framed {
    type Item = Result<WireFrame, ProviderError>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        /// Maximum consecutive chunks that produce zero wire frames (for
        /// example SSE comment-only keepalives) before yielding back to the
        /// executor so deadlines and sibling tasks stay responsive.
        const MAX_EMPTY_CHUNKS: usize = 64;

        let this = self.get_mut();
        let mut empty_chunks = 0usize;
        loop {
            if let Some(frame) = this.ready.pop_front() {
                // A failure is the last frame.
                if frame.is_err() {
                    (this.body, this.ready) = Default::default();
                }
                return Poll::Ready(Some(frame));
            }
            let Some(body) = &mut this.body else {
                return Poll::Ready(None);
            };
            match ready!(body.poll_next_unpin(cx)) {
                Some(Ok(chunk)) => {
                    let next_bytes = this.bytes_read.checked_add(chunk.len());
                    if let Some(limit) = this.max_bytes
                        && next_bytes.is_none_or(|total| total > limit)
                    {
                        this.body = None;
                        this.ready.clear();
                        return Poll::Ready(Some(Err(ProviderError::TooLarge { limit })));
                    }
                    this.bytes_read = next_bytes.unwrap_or(usize::MAX);
                    this.ready.extend(this.framer.push(&chunk).map(|frame| {
                        frame.map_err(|size| {
                            ProviderError::Response(format!("the reply sent a frame of {size}"))
                        })
                    }));
                    if this.ready.is_empty() {
                        empty_chunks = empty_chunks.saturating_add(1);
                        if empty_chunks >= MAX_EMPTY_CHUNKS {
                            cx.waker().wake_by_ref();
                            return Poll::Pending;
                        }
                    }
                }
                Some(Err(error)) => {
                    this.ready
                        .push_back(Err(ProviderError::from_transport_error(error)));
                }
                None => {
                    this.body = None;
                    this.ready.extend(this.framer.finish().map(Ok));
                }
            }
        }
    }
}

/// The provider's transport request id, when it names such a header and the
/// reply carries a non-empty value.
pub(crate) fn request_id_from(headers: &http::HeaderMap, header: Option<&str>) -> Option<String> {
    header.and_then(|header| {
        headers
            .get(header)
            .and_then(|value| value.to_str().ok())
            .filter(|value| !value.is_empty())
            .map(str::to_string)
    })
}

/// Defaults byte-body requests to `application/json`, including bodyless GETs.
/// Preserves an explicitly supplied content type.
fn content_type(request: &mut http::Request<Body>) {
    if matches!(request.body(), Body::Bytes(_)) {
        request
            .headers_mut()
            .entry(http::header::CONTENT_TYPE)
            .or_insert(http::HeaderValue::from_static("application/json"));
    }
}

/// Add `Accept: text/event-stream` to an SSE request, without overriding an
/// `Accept` the wire set itself.
fn accept_header(request: &mut http::Request<Body>, framing: Framing) {
    content_type(request);
    if framing == Framing::Sse {
        request
            .headers_mut()
            .entry("Accept")
            .or_insert(http::HeaderValue::from_static("text/event-stream"));
    }
}

/// Whether a reply's content type is not the event stream an SSE wire asked
/// for: the framer would silently produce no frames, which reads as
/// truncation rather than as the wrong endpoint. A reply that names no
/// content type at all is accepted only by a wire that opted in.
///
/// The one predicate both paths ask, so a unary reply and a streamed one
/// cannot disagree about what the provider sent.
fn wrong_content_type(
    headers: &http::HeaderMap,
    framing: Framing,
    relaxed: bool,
) -> Option<http_client::Error> {
    if framing != Framing::Sse {
        return None;
    }
    let Some(content_type) = headers.get(&http::header::CONTENT_TYPE) else {
        return (!relaxed)
            .then(|| http_client::Error::InvalidContentType(http::HeaderValue::from_static("")));
    };
    let event_stream = content_type
        .to_str()
        .ok()
        .and_then(|value| value.parse::<mime::Mime>().ok())
        .is_some_and(|mime_type| {
            matches!(
                (mime_type.type_(), mime_type.subtype()),
                (mime::TEXT, mime::EVENT_STREAM)
            )
        });
    (!event_stream).then(|| http_client::Error::InvalidContentType(content_type.clone()))
}
