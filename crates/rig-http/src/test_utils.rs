//! HTTP client doubles for tests of code that sends through an
//! [`HttpClientExt`].

use std::{
    collections::VecDeque,
    future::{self, Future},
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

use bytes::Bytes;

use crate::{
    http_client::{self, Error, HttpClientExt, Request, RequestBody, Response, ResponseBody},
    wasm_compat::WasmCompatSend,
};

/// The reply a double gives when it has none scripted: the request reached a
/// transport that has no answer for it.
fn not_implemented() -> MockHttpResponse {
    MockHttpResponse::error(http::StatusCode::NOT_IMPLEMENTED, "")
}

/// `mutex`'s value, also after a panic poisoned it.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A reply with `status`, `headers` and `body`.
fn reply(
    status: http::StatusCode,
    headers: http::HeaderMap,
    body: ResponseBody,
) -> Result<Response<ResponseBody>, Error> {
    let mut response = Response::builder()
        .status(status)
        .body(body)
        .map_err(http_client::Error::Protocol)?;
    *response.headers_mut() = headers;
    Ok(response)
}

/// An event-stream reply whose body is `body`.
fn event_stream(body: ResponseBody) -> Result<Response<ResponseBody>, Error> {
    let mut headers = http::HeaderMap::new();
    headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("text/event-stream"),
    );
    reply(http::StatusCode::OK, headers, body)
}

/// The bytes `body` sends: a multipart form encoded with a fixed boundary.
fn body_bytes(body: RequestBody) -> Bytes {
    match body {
        RequestBody::Bytes(bytes) => bytes,
        RequestBody::Multipart(form) => form.boundary("recording-http-client").encode().1,
    }
}

/// Request data captured by [`RecordingHttpClient`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapturedHttpRequest {
    /// Request URI.
    pub uri: String,
    /// Request headers.
    pub headers: http::HeaderMap,
    /// Request body bytes.
    pub body: Bytes,
}

/// A fixed HTTP reply. Used alone as a client, it does not record requests.
/// The default is an empty 200 response.
#[derive(Clone, Debug, Default)]
pub struct MockHttpResponse {
    /// HTTP status returned verbatim.
    pub status: http::StatusCode,
    /// Response headers, including any repeated values.
    pub headers: http::HeaderMap,
    /// The complete response body.
    pub body: Bytes,
}

impl MockHttpResponse {
    /// Return `body` with the given status and headers.
    pub fn new(status: http::StatusCode, body: Bytes, headers: http::HeaderMap) -> Self {
        Self {
            status,
            headers,
            body,
        }
    }

    /// Create a successful response from bytes.
    pub fn success(body: impl Into<Bytes>) -> Self {
        Self {
            body: body.into(),
            ..Self::default()
        }
    }

    /// Create a successful response carrying `content_type`.
    pub fn success_typed(body: impl Into<Bytes>, content_type: &'static str) -> Self {
        let mut headers = http::HeaderMap::new();
        headers.insert(
            http::header::CONTENT_TYPE,
            http::HeaderValue::from_static(content_type),
        );
        Self::new(http::StatusCode::OK, body.into(), headers)
    }

    /// Create a non-success reply with no headers of interest.
    pub fn error(status: http::StatusCode, message: impl Into<String>) -> Self {
        Self::error_with_headers(status, message, http::HeaderMap::new())
    }

    /// Create a non-success reply carrying `headers`.
    pub fn error_with_headers(
        status: http::StatusCode,
        message: impl Into<String>,
        headers: http::HeaderMap,
    ) -> Self {
        Self::new(status, message.into().into(), headers)
    }

    fn into_response(self) -> Result<Response<ResponseBody>, Error> {
        reply(self.status, self.headers, ResponseBody::Complete(self.body))
    }
}

impl HttpClientExt for MockHttpResponse {
    fn send(
        &self,
        _req: Request<RequestBody>,
    ) -> impl Future<Output = Result<Response<ResponseBody>, Error>> + WasmCompatSend + 'static
    {
        future::ready(self.clone().into_response())
    }
}

/// An [`HttpClientExt`] implementation that records unary requests and returns
/// a fixed response.
#[derive(Clone, Debug, Default)]
pub struct RecordingHttpClient {
    requests: Arc<Mutex<Vec<CapturedHttpRequest>>>,
    response: Arc<Mutex<MockHttpResponse>>,
}

impl RecordingHttpClient {
    /// A client that answers every unary request with `response`.
    pub fn scripted(response: MockHttpResponse) -> Self {
        Self {
            requests: Arc::default(),
            response: Arc::new(Mutex::new(response)),
        }
    }

    /// Create a client that returns `response_body` for unary requests.
    pub fn new(response_body: impl Into<Bytes>) -> Self {
        Self::scripted(MockHttpResponse::success(response_body))
    }

    /// Create a client that answers every request with a non-success reply.
    pub fn with_error(status: http::StatusCode, message: impl Into<String>) -> Self {
        Self::scripted(MockHttpResponse::error(status, message))
    }

    /// Create a client that answers every request with a non-success reply
    /// carrying `headers`.
    pub fn with_error_headers(
        status: http::StatusCode,
        message: impl Into<String>,
        headers: http::HeaderMap,
    ) -> Self {
        Self::scripted(MockHttpResponse::error_with_headers(
            status, message, headers,
        ))
    }

    /// Return the requests captured so far.
    pub fn requests(&self) -> Vec<CapturedHttpRequest> {
        lock(&self.requests).clone()
    }

    fn record_request(&self, uri: String, headers: http::HeaderMap, body: Bytes) {
        lock(&self.requests).push(CapturedHttpRequest { uri, headers, body });
    }
}

impl HttpClientExt for RecordingHttpClient {
    fn send(
        &self,
        req: Request<RequestBody>,
    ) -> impl Future<Output = Result<Response<ResponseBody>, Error>> + WasmCompatSend + 'static
    {
        let response = lock(&self.response).clone();
        let (parts, body) = req.into_parts();
        self.record_request(parts.uri.to_string(), parts.headers, body_bytes(body));
        future::ready(response.into_response())
    }
}

/// An [`HttpClientExt`] implementation that records requests and returns one
/// scripted response per request, its body as one chunk.
///
/// This is useful for testing retry and recovery paths through real provider
/// request/response conversion without live credentials.
#[derive(Clone, Debug, Default)]
pub struct SequencedHttpClient {
    requests: Arc<Mutex<Vec<CapturedHttpRequest>>>,
    responses: Arc<Mutex<VecDeque<MockHttpResponse>>>,
}

impl SequencedHttpClient {
    /// Create a client that returns the supplied responses in order.
    pub fn new(responses: impl IntoIterator<Item = MockHttpResponse>) -> Self {
        Self {
            requests: Arc::new(Mutex::new(Vec::new())),
            responses: Arc::new(Mutex::new(responses.into_iter().collect())),
        }
    }

    /// Return the requests captured so far.
    pub fn requests(&self) -> Vec<CapturedHttpRequest> {
        lock(&self.requests).clone()
    }

    /// Return the number of scripted responses that have not been consumed.
    pub fn remaining_responses(&self) -> usize {
        lock(&self.responses).len()
    }
}

impl HttpClientExt for SequencedHttpClient {
    fn send(
        &self,
        req: Request<RequestBody>,
    ) -> impl Future<Output = Result<Response<ResponseBody>, Error>> + WasmCompatSend + 'static
    {
        let (parts, body) = req.into_parts();
        let body = match body {
            RequestBody::Bytes(bytes) => bytes,
            RequestBody::Multipart(_) => Bytes::new(),
        };
        lock(&self.requests).push(CapturedHttpRequest {
            uri: parts.uri.to_string(),
            headers: parts.headers,
            body,
        });
        let response = lock(&self.responses).pop_front();
        future::ready(response.unwrap_or_else(not_implemented).into_response())
    }
}

/// A mock HTTP client that answers every request with pre-built SSE bytes.
#[derive(Clone, Debug, Default)]
pub struct MockStreamingClient {
    /// Bytes returned as a single streaming response chunk.
    pub sse_bytes: Bytes,
}

impl HttpClientExt for MockStreamingClient {
    fn send(
        &self,
        _req: Request<RequestBody>,
    ) -> impl Future<Output = Result<Response<ResponseBody>, Error>> + WasmCompatSend + 'static
    {
        future::ready(event_stream(ResponseBody::Complete(self.sse_bytes.clone())))
    }
}

/// A mock HTTP client that never answers, as a provider that accepts a
/// request and then sends nothing.
#[derive(Clone, Debug, Default)]
pub struct SilentStreamingClient;

impl HttpClientExt for SilentStreamingClient {
    fn send(
        &self,
        _req: Request<RequestBody>,
    ) -> impl Future<Output = Result<Response<ResponseBody>, Error>> + WasmCompatSend + 'static
    {
        future::pending()
    }
}

/// A mock HTTP client that answers at once, then sends each of `chunks`
/// `gap` after the last, then holds the body open.
#[derive(Clone, Debug, Default)]
pub struct PacedStreamingClient {
    /// The body's chunks, in order.
    pub chunks: Vec<&'static str>,
    /// The wait before each chunk.
    pub gap: std::time::Duration,
}

impl HttpClientExt for PacedStreamingClient {
    fn send(
        &self,
        _req: Request<RequestBody>,
    ) -> impl Future<Output = Result<Response<ResponseBody>, Error>> + WasmCompatSend + 'static
    {
        let (chunks, gap) = (self.chunks.clone(), self.gap);
        let byte_stream =
            futures::StreamExt::then(futures::stream::iter(chunks), move |chunk| async move {
                crate::wasm_compat::sleep(gap).await;
                Ok::<Bytes, http_client::Error>(Bytes::from_static(chunk.as_bytes()))
            });
        let byte_stream = futures::StreamExt::chain(byte_stream, futures::stream::pending());
        future::ready(event_stream(ResponseBody::stream(byte_stream)))
    }
}

/// An [`HttpClientExt`] implementation that returns one scripted stream of byte
/// chunks, once.
#[derive(Debug, Clone, Default)]
pub struct SequencedStreamingHttpClient {
    chunks: Arc<Mutex<Option<Vec<Result<Bytes, Error>>>>>,
}

impl SequencedStreamingHttpClient {
    /// Create a streaming client from the chunks it should yield.
    pub fn new(chunks: Vec<Result<Bytes, Error>>) -> Self {
        Self {
            chunks: Arc::new(Mutex::new(Some(chunks))),
        }
    }
}

impl HttpClientExt for SequencedStreamingHttpClient {
    fn send(
        &self,
        _req: Request<RequestBody>,
    ) -> impl Future<Output = Result<Response<ResponseBody>, Error>> + WasmCompatSend + 'static
    {
        future::ready(match lock(&self.chunks).take() {
            Some(chunks) => event_stream(ResponseBody::stream(futures::stream::iter(chunks))),
            None => reply(
                http::StatusCode::INTERNAL_SERVER_ERROR,
                http::HeaderMap::new(),
                ResponseBody::Complete(Bytes::from_static(
                    b"streaming chunks should only be consumed once",
                )),
            ),
        })
    }
}
