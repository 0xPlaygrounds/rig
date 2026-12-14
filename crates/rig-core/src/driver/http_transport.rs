//! The HTTP transport: any [`HttpClientExt`] sends [`Encoded`] requests and
//! delivers their replies as [`WireFrame`]s. It owns every HTTP concern:
//! headers, framing, status and content-type checks, and request ids.

use std::collections::VecDeque;
use std::task::{Poll, ready};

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
        let mode = exchange.mode;
        request.extensions_mut().extend(exchange.extensions);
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
        let path = request.uri().path().to_owned();
        let request = request.map(|body| match body {
            Body::Bytes(bytes) => RequestBody::Bytes(bytes.into()),
            Body::Multipart(form) => RequestBody::Multipart(form),
        });
        let exchange = HttpExchange {
            clock: exchange.clock,
            framing,
            request_id_header,
            relaxed_content_type,
            scrub_error_body,
            max_response_bytes,
        };
        let http = self.clone();
        Opening::new(async move {
            let opened = match HttpClientExt::send(&http, request).await {
                Ok(response) => exchange.reply(response, streamed).await,
                Err(error) => Opened::failed(exchange.rejection(error)),
            };
            Ok(opened.with_route(path))
        })
    }
}

struct HttpExchange {
    clock: Option<super::policy::SharedClock>,
    framing: Framing,
    request_id_header: Option<&'static str>,
    relaxed_content_type: bool,
    scrub_error_body: bool,
    max_response_bytes: Option<usize>,
}

impl HttpExchange {
    async fn reply(
        self,
        response: http::Response<http_client::BoxedStream>,
        streamed: Option<Framer>,
    ) -> Opened<WireFrame> {
        let (parts, body) = response.into_parts();
        let status = parts.status;
        let headers = parts.headers;
        let scrub = self.scrub_error_body;
        let id_header = self.request_id_header;
        let result = if !status.is_success() {
            if scrub {
                return self.refused(status, headers, body);
            }
            Ok(self.refused(status, headers.clone(), body))
        } else if let Some(error) =
            wrong_content_type(&headers, self.framing, self.relaxed_content_type)
        {
            Err(self.classify_http_error(error, None))
        } else if let Some(framer) = streamed {
            Ok(framed(body, framer, self.max_response_bytes))
        } else {
            self.whole(body).await
        };
        let opened = match result {
            Ok(opened) => opened,
            Err(error) if scrub => return Opened::failed(error),
            Err(error) => Opened::failed(error),
        };
        opened
            .with_request_id(request_id_from(&headers, id_header))
            .with_http(status, headers)
    }

    // Publish the refusal before polling its body. The final frame refines
    // the classification or supersedes it with a size violation.
    fn refused(
        self,
        status: http::StatusCode,
        headers: http::HeaderMap,
        body: http_client::BoxedStream,
    ) -> Opened<WireFrame> {
        let head =
            http_client::Error::non_success_with_details(status, headers.clone(), String::new());
        let provisional = self.rejection(head);
        let mut opened = Opened::new(futures::stream::once(async move {
            let error = match self.max_response_bytes {
                Some(limit) => {
                    let text = http_client::read_limited_error_body(body, limit)
                        .await
                        .ok_or(ProviderError::TooLarge { limit })?;
                    http_client::Error::non_success_with_details(status, headers, text)
                }
                None => http_client::into_status_error(status, headers, body).await,
            };
            Err(self.rejection(error))
        }));
        opened.meta.provisional = Some(Box::new(provisional));
        opened
    }

    fn rejection(&self, error: http_client::Error) -> ProviderError {
        let id = error
            .non_success_headers()
            .and_then(|headers| request_id_from(headers, self.request_id_header));
        self.classify_http_error(error, id)
    }

    fn classify_http_error(
        &self,
        error: http_client::Error,
        request_id: Option<String>,
    ) -> ProviderError {
        let classified = ProviderError::from_transport_error(error);
        if !self.scrub_error_body {
            return classified.with_provider_request_id(request_id);
        }
        match classified {
            ProviderError::ProviderResponse(response) => {
                ProviderError::ProviderResponse(response.scrubbed(|| match &self.clock {
                    Some(clock) => clock.0.system_time(),
                    None => super::RetryPolicy::wall_system_time(),
                }))
            }
            other => {
                let class = other.failure_class();
                let detail = format!("HTTP transport error ({class})");
                let scrubbed = if class.is_transient() {
                    http_client::Error::transient(detail)
                } else {
                    http_client::Error::permanent(detail)
                };
                ProviderError::Http(scrubbed.into())
            }
        }
    }

    async fn whole(
        &self,
        body: http_client::BoxedStream,
    ) -> Result<Opened<WireFrame>, ProviderError> {
        let bytes = match self.max_response_bytes {
            Some(limit) => {
                let read = http_client::read_bounded(body, limit).await;
                if read.truncated {
                    return Err(ProviderError::TooLarge { limit });
                }
                read.failure.map_or(Ok(read.bytes), Err)
            }
            None => http_client::read_all(body).await,
        }
        .map_err(|error| self.classify_http_error(error, None))?;
        let body = bytes.as_ref();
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
        Ok(opened)
    }
}

/// Drain each chunk before reading another. A failure is the last frame.
fn framed(
    body: http_client::BoxedStream,
    mut framer: Framer,
    limit: Option<usize>,
) -> Opened<WireFrame> {
    let mut body = Some(body);
    let mut remaining = limit.unwrap_or_default();
    let mut frames = VecDeque::new();
    Opened::new(futures::stream::poll_fn(move |cx| {
        // Yield even on an endless run of ready SSE keepalives.
        for _ in 0..64 {
            if !frames.is_empty() {
                break;
            }
            let Some(stream) = &mut body else {
                return Poll::Ready(None);
            };
            let chunk = match ready!(stream.poll_next_unpin(cx)) {
                Some(Ok(chunk)) => chunk,
                Some(Err(error)) => {
                    body = None;
                    return Poll::Ready(Some(Err(ProviderError::from_transport_error(error))));
                }
                None => {
                    body = None;
                    return Poll::Ready(framer.finish().map(Ok));
                }
            };
            if let Some(limit) = limit {
                let Some(left) = remaining.checked_sub(chunk.len()) else {
                    body = None;
                    return Poll::Ready(Some(Err(ProviderError::TooLarge { limit })));
                };
                remaining = left;
            }
            for frame in framer.push(&chunk) {
                match frame {
                    Ok(frame) => frames.push_back(Ok(frame)),
                    Err(size) => {
                        body = None;
                        let detail = format!("the reply sent a frame of {size}");
                        frames.push_back(Err(ProviderError::Response(detail)));
                        break;
                    }
                }
            }
        }
        if let Some(frame) = frames.pop_front() {
            return Poll::Ready(Some(frame));
        }
        cx.waker().wake_by_ref();
        Poll::Pending
    }))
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
