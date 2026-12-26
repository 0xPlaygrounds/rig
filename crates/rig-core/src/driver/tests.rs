//! The driver's own tests, over a fake wire and a fake socket.
//!
//! These are the tests that used to live per provider or in
//! `http_client/sse/tests.rs`: the non-success funnel's four cells, the
//! connect-error-is-the-only-item rule, paging, and the property the whole
//! model exists for: a unary reply and a streamed reply of the same content
//! fold to the same response.

mod deadline;

use bytes::Bytes;
use futures::StreamExt;
use serde_json::json;

use super::{Model, Transport};
use crate::completion::CompletionRequest;
use crate::error::{EncodeError, ProviderError};
use crate::http_client::framing::Framing;
use crate::message::{CallId, ToolName};
use crate::operation::{Block, Completion, Finish};
use crate::streaming::Streamed;
use crate::test_utils::{
    MockHttpResponse, MockStreamingClient, NonSuccessStreamingClient, PacedStreamingClient,
    RecordingHttpClient, SequencedHttpClient, SilentStreamingClient, TraceCapture,
};
use crate::wire::{
    Body, Decoder, Descriptor, Encoded, Flow, Mode, Operation, Out, Reader, Wire, WireEvent,
    WireFrame,
};

/// Fold one reply of `wire` over `http`.
pub(crate) async fn call<W, H>(
    wire: &W,
    http: &H,
    request: <W::Op as Operation>::Request,
) -> Result<<W::Op as Operation>::Response, ProviderError>
where
    W: Wire,
    H: Transport<W>,
{
    Model::new(wire.clone(), http.clone()).call(request).await
}

/// One streamed reply of `wire` over `http`.
pub(crate) fn stream<W, H>(
    wire: &W,
    http: &H,
    request: <W::Op as Operation>::Request,
) -> Result<Streamed<W::Op>, ProviderError>
where
    W: Wire,
    H: Transport<W>,
{
    Model::new(wire.clone(), http.clone()).stream(request)
}

/// The usage of one reply of `wire` over `http` in `mode`.
///
/// # Panics
///
/// When the reply does not fold.
pub(crate) async fn reply_usage<W, T>(
    wire: W,
    http: T,
    mode: crate::wire::Mode,
) -> crate::completion::Usage
where
    W: crate::wire::Wire<Op = crate::operation::Completion>,
    T: Transport<W>,
{
    let model = Model::new(wire, http);
    let request = crate::completion::CompletionRequest::new("hi");
    let response = match mode {
        crate::wire::Mode::Unary => model.call(request).await,
        crate::wire::Mode::Streaming => match model.stream(request) {
            Ok(stream) => stream.finish().await,
            Err(error) => Err(error),
        },
    }
    .unwrap_or_else(|error| panic!("the reply folds: {error}"));
    response.usage
}

// ── the fake completion wire ────────────────────────────────────────────

/// A wire whose reply is either a whole message (`{"text":…}`) or a stream
/// of the same shape's deltas — the Anthropic/OpenAI split, in miniature.
#[derive(Clone, Debug, PartialEq)]
struct Echo {
    framing: Framing,
    request_id_header: Option<&'static str>,
    relaxed_content_type: bool,
    scrub_error_body: bool,
}

impl Echo {
    fn unary() -> Self {
        Self {
            framing: Framing::Whole,
            request_id_header: Some("request-id"),
            relaxed_content_type: false,
            scrub_error_body: false,
        }
    }

    fn streaming() -> Self {
        Self {
            framing: Framing::Sse,
            request_id_header: Some("request-id"),
            relaxed_content_type: false,
            scrub_error_body: false,
        }
    }

    /// A wire whose *unary* reply is an event stream — the Responses
    /// endpoint's shape on a dialect that always streams.
    fn sse_unary() -> Self {
        Self::streaming()
    }

    fn relaxed(mut self) -> Self {
        self.relaxed_content_type = true;
        self
    }
}

/// One frame of the fake wire.
#[derive(serde::Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Frame {
    /// The whole message: the unary reply's shape.
    Message { text: String, usage: Usage },
    /// One text delta.
    Delta { text: String },
    /// The provider's own end of turn.
    Stop { usage: Usage },
    /// A whole tool call whose block the provider declared complete, ending
    /// the turn when it carries usage.
    Tool {
        name: String,
        arguments: String,
        usage: Option<Usage>,
    },
    /// The provider's in-band failure, ending the stream without an end.
    Error {
        message: String,
        text: Option<String>,
    },
}

#[derive(Clone, Copy, serde::Deserialize)]
struct Usage {
    output_tokens: u64,
}

struct EchoDecoder;

impl Decoder<Completion> for EchoDecoder {
    type Event = Frame;

    fn classify(&self, frame: WireFrame) -> WireEvent<Self::Event> {
        use crate::providers::internal::wire::classify_tagged_value;
        match classify_tagged_value(
            &frame.as_str(),
            "type",
            |kind| matches!(kind, "message" | "delta" | "stop" | "tool" | "error"),
            4,
        ) {
            WireEvent::Known(value) => match serde_json::from_value(value) {
                Ok(event) => WireEvent::Known(event),
                Err(error) => WireEvent::Corrupt(error),
            },
            WireEvent::Unknown { event_type, value } => WireEvent::Unknown { event_type, value },
            WireEvent::Corrupt(error) => WireEvent::Corrupt(error),
        }
    }

    fn decode(
        &mut self,
        event: Frame,
        mut out: Out<'_, Completion>,
    ) -> Result<Flow, ProviderError> {
        match event {
            // A whole message is the stream's text and end in one frame.
            Frame::Message { text, usage } => {
                out.run(Block::Text, &text)?;
                return self.end(out, usage);
            }
            Frame::Delta { text } => {
                out.run(Block::Text, &text)?;
            }
            Frame::Stop { usage } => return self.end(out, usage),
            Frame::Error { message, text } => {
                if let Some(text) = text {
                    out.run(Block::Text, &text)?;
                }
                return Err(ProviderError::Provider(message));
            }
            Frame::Tool {
                name,
                arguments,
                usage,
            } => {
                out.end_run()?;
                let name = ToolName::new(name)
                    .map_err(|error| ProviderError::Response(error.to_string()))?;
                let index = out.fresh_index();
                out.whole(
                    index,
                    Block::Call {
                        id: CallId::from_wire("call_1"),
                        name,
                    },
                    serde_json::Value::Null,
                    &arguments,
                )?;
                if let Some(usage) = usage {
                    return self.end(out, usage);
                }
            }
        }
        Ok(Flow::More)
    }
}

impl EchoDecoder {
    fn end(&mut self, mut out: Out<'_, Completion>, usage: Usage) -> Result<Flow, ProviderError> {
        out.end_run()?;
        Ok(out.end(Finish {
            usage: crate::completion::Usage {
                output_tokens: Some(usage.output_tokens),
                ..crate::completion::Usage::default()
            },
            model: Some("echo-1".to_owned()),
            ..Finish::default()
        }))
    }
}

impl crate::completion::ReplayTarget for Echo {
    fn map_option(
        &self,
        _request: &crate::completion::CompletionRequest,
        option: crate::completion::options::SetOption<'_>,
    ) -> crate::completion::options::Mapping {
        crate::test_utils::refuse_options(option)
    }

    /// `alpha` and `omega`, in the order `fields` lists them.
    fn refused_fields(
        &self,
        _request: &crate::completion::CompletionRequest,
        fields: &serde_json::Map<String, serde_json::Value>,
    ) -> Vec<(&'static str, String)> {
        fields
            .keys()
            .filter_map(|key| ["alpha", "omega"].into_iter().find(|name| name == key))
            .map(|name| (name, "the echo wire has no such field".to_owned()))
            .collect()
    }

    fn api(&self) -> crate::message::Api {
        crate::message::Api::from_static("echo.chat")
    }

    fn provider(&self) -> &str {
        "echo"
    }

    fn model(&self) -> &str {
        "echo-1"
    }

    fn accepts(&self, _model: &str) -> crate::completion::Accepts {
        crate::completion::Accepts::ALL
    }
}

/// The unary `message` document the fake wire's frames add up to: delta
/// texts append, a stop gives the usage, a whole message or call is kept.
#[derive(Default)]
struct EchoDocument(Option<serde_json::Map<String, serde_json::Value>>);

impl crate::wire::document::Reassemble<Frame> for EchoDocument {
    fn absorb(&mut self, frame: &Frame) {
        let document = self.0.get_or_insert_with(|| {
            serde_json::Map::from_iter([
                ("type".to_owned(), json!("message")),
                ("text".to_owned(), json!("")),
            ])
        });
        let usage = |usage: &Usage| json!({"output_tokens": usage.output_tokens});
        match frame {
            Frame::Message { text, usage: used } => {
                *document = serde_json::Map::from_iter([
                    ("type".to_owned(), json!("message")),
                    ("text".to_owned(), json!(text)),
                    ("usage".to_owned(), usage(used)),
                ]);
            }
            Frame::Delta { text } => {
                if let Some(serde_json::Value::String(held)) = document.get_mut("text") {
                    held.push_str(text);
                }
            }
            Frame::Stop { usage: used } => {
                document.insert("usage".to_owned(), usage(used));
            }
            Frame::Tool {
                name,
                arguments,
                usage: used,
            } => {
                document.insert("name".to_owned(), json!(name));
                document.insert("arguments".to_owned(), json!(arguments));
                if let Some(used) = used {
                    document.insert("usage".to_owned(), usage(used));
                }
            }
            Frame::Error { .. } => {}
        }
    }

    fn finish(self) -> serde_json::Value {
        self.0
            .map_or(serde_json::Value::Null, serde_json::Value::Object)
    }
}

impl Wire for Echo {
    type Op = Completion;
    type Payload = Encoded;
    type Frame = WireFrame;

    fn describe(&self) -> Descriptor<'_> {
        Descriptor::new("echo").model("echo-1").replay(self)
    }

    fn encode(&self, request: CompletionRequest, _mode: Mode) -> Result<Encoded, EncodeError> {
        if let Some(hook) = deadline::ON_ENCODE.take() {
            hook()?;
        }
        let body = serde_json::to_vec(&serde_json::json!({
            "messages": request.chat_history.len(),
        }))?;
        let request =
            http::Request::post("https://echo.invalid/v1/messages").body(Body::Bytes(body))?;
        let mut encoded =
            Encoded::new(request, self.framing).with_request_id_header(self.request_id_header);
        if self.scrub_error_body {
            encoded = encoded.with_scrubbed_error_body();
        }
        Ok(if self.relaxed_content_type {
            encoded.with_relaxed_content_type()
        } else {
            encoded
        })
    }

    fn decoder(&self) -> Reader<Self::Op, Self::Frame> {
        Reader::new(EchoDecoder, EchoDocument::default)
    }
}

fn prompt() -> CompletionRequest {
    CompletionRequest::new("say hi")
}

// ── the property the model exists for ───────────────────────────────────

const UNARY_BODY: &str = r#"{"type":"message","text":"hi there","usage":{"output_tokens":3}}"#;

// ── the non-success funnel: four cells ──────────────────────────────────

// ── the two paths read the same reply the same way ──────────────────────

/// A wire whose unary reply is an event stream: an SSE framer over a JSON
/// body yields no frames at all, so accepting the reply would fold to a
/// contentless success instead of naming the wrong endpoint.
#[tokio::test]
async fn a_unary_reply_that_is_not_the_event_stream_it_asked_for_fails_the_call() {
    let http = SequencedHttpClient::new([MockHttpResponse::success_typed(
        r#"{"error":"this endpoint speaks JSON"}"#,
        "application/json",
    )]);
    let error = call(&Echo::sse_unary(), &http, prompt())
        .await
        .expect_err("a JSON reply to an SSE wire is the wrong endpoint");
    assert!(
        error.to_string().contains("content type"),
        "the error names what was wrong: {error}"
    );
}

/// The opt-out the gateway that replays Responses bodies without a content
/// type needs; it is a wire's declaration, not a reply's accident.
#[tokio::test]
async fn a_relaxed_wire_still_reads_a_unary_reply_that_names_no_content_type() {
    let http =
        SequencedHttpClient::new([MockHttpResponse::success(format!("data: {UNARY_BODY}\n\n"))]);
    let response = call(&Echo::sse_unary().relaxed(), &http, prompt())
        .await
        .expect("the reply decodes");
    assert_eq!(text_of(&response), Some("hi there"));
}

// ── streaming semantics ─────────────────────────────────────────────────

/// A streaming transport that hands the non-success *response* back as `Ok`:
/// the driver rejects it on status, and the reply's status, headers, request
/// id and body are the error — the only item.
#[tokio::test]
async fn a_non_success_streaming_response_is_rejected_as_the_streams_only_item() {
    let mut headers = http::HeaderMap::new();
    headers.insert("retry-after", http::HeaderValue::from_static("13"));
    headers.insert("request-id", http::HeaderValue::from_static("req_3"));
    let http = NonSuccessStreamingClient {
        status: http::StatusCode::SERVICE_UNAVAILABLE,
        headers,
        body: Bytes::from_static(b"{\"error\":\"down\"}"),
    };
    let frames = stream(&Echo::streaming(), &http, prompt()).expect("the stream opens");
    let items: Vec<_> = frames.collect().await;
    assert_eq!(items.len(), 1, "nothing follows the rejection: {items:?}");
    let error = items
        .into_iter()
        .next()
        .expect("one item")
        .expect_err("the item is the rejected reply");
    assert_eq!(
        error.provider_response_status(),
        Some(http::StatusCode::SERVICE_UNAVAILABLE)
    );
    assert_eq!(error.provider_request_id(), Some("req_3"));
    assert_eq!(
        error
            .provider_response_headers()
            .and_then(|headers| headers.get("retry-after"))
            .and_then(|value| value.to_str().ok()),
        Some("13")
    );
    assert!(
        error
            .provider_response_body()
            .is_some_and(|body| body.contains("down")),
        "the reply body is the error: {error:?}"
    );
}

/// A response hook that refuses every reply as a 429 carrying a request id.
struct RefuseWithId;

impl crate::http_client::HttpMiddleware for RefuseWithId {
    fn after_response<'a>(
        &'a self,
        _exchange: crate::http_client::Exchange<'a>,
        _status: http::StatusCode,
        _headers: &'a http::HeaderMap,
    ) -> crate::wasm_compat::WasmBoxedFuture<'a, Result<(), crate::http_client::Error>> {
        let mut headers = http::HeaderMap::new();
        headers.insert("request-id", http::HeaderValue::from_static("req_mw"));
        Box::pin(async move {
            Err(crate::http_client::Error::non_success_with_details(
                http::StatusCode::TOO_MANY_REQUESTS,
                headers,
                "refused".to_owned(),
            ))
        })
    }
}

fn quota_chunk_error() -> crate::http_client::Error {
    let mut headers = http::HeaderMap::new();
    headers.insert("request-id", http::HeaderValue::from_static("private-id"));
    crate::http_client::Error::non_success_with_details(
        http::StatusCode::TOO_MANY_REQUESTS,
        headers,
        r#"{"error":{"type":"insufficient_quota","message":"private-detail"}}"#.into(),
    )
}

#[tokio::test]
async fn streamed_chunk_failures_obey_the_same_privacy_policy_after_output() {
    use crate::http_client::Error;
    use crate::test_utils::SequencedStreamingHttpClient;

    for scrub in [false, true] {
        for (error, transient) in [
            (Error::transient("private-detail"), true),
            (Error::permanent("private-detail"), false),
            (quota_chunk_error(), false),
        ] {
            let http = SequencedStreamingHttpClient::new(vec![
                Ok(Bytes::from_static(b"data: {}\n\n")),
                Err(error),
            ]);
            let mut payload = Echo::streaming()
                .encode(prompt(), Mode::Streaming)
                .expect("encodes");
            payload.scrub_error_body = scrub;
            let exchange = super::Exchange::new(Mode::Streaming);
            let mut frames = Transport::<Echo>::send(&http, payload, exchange)
                .await
                .expect("opens")
                .frames;
            assert!(matches!(frames.next_frame().await, Some(Ok(_))));
            let Some(Err(error)) = frames.next_frame().await else {
                panic!("expected a terminal chunk error");
            };
            assert_eq!(error.is_retryable(), transient);
            assert_eq!(format!("{error:?} {error}").contains("private-"), !scrub);
            if scrub {
                assert!(error.provider_response_headers().is_none());
                assert!(error.provider_request_id().is_none());
            }
            assert!(frames.next_frame().await.is_none());
        }
    }
}

#[tokio::test]
async fn a_scrubbed_chunk_error_does_not_inherit_the_opening_request_id() {
    use crate::http_client::{Error, HttpClientExt, RequestBody, Response, ResponseBody};
    use crate::test_utils::SequencedStreamingHttpClient;
    use crate::wasm_compat::WasmCompatSend;

    #[derive(Clone)]
    struct WithOpeningId(SequencedStreamingHttpClient);

    impl HttpClientExt for WithOpeningId {
        fn send(
            &self,
            request: http::Request<RequestBody>,
        ) -> impl Future<Output = Result<Response<ResponseBody>, Error>> + WasmCompatSend + 'static
        {
            let reply = HttpClientExt::send(&self.0, request);
            async move {
                let mut response = reply.await?;
                response.headers_mut().insert(
                    "request-id",
                    http::HeaderValue::from_static("private-opening"),
                );
                Ok(response)
            }
        }
    }

    for scrub in [false, true] {
        let http = WithOpeningId(SequencedStreamingHttpClient::new(vec![
            Ok(Bytes::from_static(
                b"data: {\"type\":\"delta\",\"text\":\"hi\"}\n\n",
            )),
            Err(quota_chunk_error()),
        ]));
        let mut wire = Echo::streaming();
        wire.scrub_error_body = scrub;
        let mut stream = Model::new(wire, http).stream(prompt()).expect("opens");
        let items = stream.by_ref().collect::<Vec<_>>().await;
        let Some(Err(error)) = items.last() else {
            panic!("expected a terminal chunk error");
        };
        let partial = stream.partial();
        assert_eq!(partial.text(), "hi");
        assert_eq!(
            partial.provider_request_id.as_deref(),
            Some("private-opening")
        );
        assert!(!error.is_retryable());
        let report = error.report();
        assert_eq!(report.http_status, Some(429));
        if scrub {
            assert!(error.provider_response_headers().is_none());
            assert!(error.provider_request_id().is_none());
            assert!(report.provider_request_id().is_none());
            assert!(!format!("{error:?} {error} {report:?}").contains("private-"));
            assert!(!json!(report).to_string().contains("private-"));
        } else {
            assert_eq!(error.provider_request_id(), Some("private-id"));
            assert_eq!(report.provider_request_id(), Some("private-id"));
        }
    }
}

/// A middleware's refusal carries the provider's request id from the
/// headers it reports, as a reply's own rejection does.
#[tokio::test]
async fn a_middleware_refusal_keeps_its_request_id() {
    let http = crate::http_client::DynHttpClient::new(RecordingHttpClient::new(UNARY_BODY))
        .with_middleware(RefuseWithId);
    let error = call(&Echo::unary(), &http, prompt())
        .await
        .expect_err("the hook refuses the reply");
    assert_eq!(
        error.provider_response_status(),
        Some(http::StatusCode::TOO_MANY_REQUESTS)
    );
    assert_eq!(error.provider_request_id(), Some("req_mw"));
}

#[test]
fn fed_replies_keep_unknown_items_and_only_the_first_failure() {
    use crate::operation::ReplyFold;
    use crate::streaming::Item;
    use crate::wire::State;

    for queued in [false, true] {
        let state = State::<Completion>::new(ReplyFold::relayed("echo"));
        let mut items = std::collections::VecDeque::new();
        items.push_back(Ok(Item::Unknown(json!("first").into())));
        if queued {
            items.push_back(Err(ProviderError::Provider("first failure".into())));
            items.push_back(Ok(Item::Unknown(json!("late").into())));
        }
        let fed = if queued {
            Err(ProviderError::Provider("later".into()))
        } else {
            Ok(()) // Without a provider end, conclusion itself fails.
        };
        let decoded = super::recorded(state, items, fed, "echo");
        let expected = |error: &ProviderError| match error {
            ProviderError::Provider(message) => queued && message == "first failure",
            ProviderError::Truncated => !queued,
            _ => false,
        };
        assert!(matches!(decoded.outcome, Err(ref error) if expected(error)));
        assert!(matches!(
            decoded.items.as_slice(),
            [Ok(Item::Unknown(value)), Err(error)] if value.value() == "first" && expected(error)
        ));
    }
}

#[test]
fn a_whole_document_even_json_null_outranks_repeated_decoder_writes() {
    use crate::operation::ModelListing;
    use crate::wire::State;

    for whole in [None, Some(json!(null)), Some(json!({"transport": 1}))] {
        let mut state = State::<ModelListing>::new(Default::default());
        if let Some(document) = whole.clone() {
            state.set_whole(document);
        }
        let mut items = Default::default();
        let mut out = Out::new(&mut state, &mut items);
        out.raw(json!("first"));
        out.raw(json!("last"));
        let expected = whole.unwrap_or_else(|| json!("last"));
        assert_eq!(state.raw(), Some(&expected));
        assert_eq!(state.reply("listing").raw, expected);
    }
}

#[test]
fn a_fed_error_keeps_the_request_id_and_outranks_the_end() {
    use crate::operation::ReplyFold;
    use crate::wire::State;

    let mut state = State::<Completion>::new(ReplyFold::relayed("echo"));
    state.request_id = Some("opening".into());
    state.end = Some(Finish::default());
    let decoded = super::recorded(
        state,
        Default::default(),
        Err(ProviderError::from_provider_body("tail")),
        "echo",
    );
    let failure = decoded.outcome.expect_err("a failed turn cannot finish");
    assert_eq!(failure.provider_request_id(), Some("opening"));
    assert!(
        matches!(decoded.items.as_slice(), [Err(error)] if error.provider_request_id() == Some("opening"))
    );
}

#[tokio::test]
async fn an_item_and_error_in_one_turn_commit_only_a_stream() {
    use super::{Backoff, Exchange, Opened, Opening, RetryPolicy};
    use crate::observer::AttemptMeta;
    use crate::streaming::{Item, StreamEvent};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    #[derive(Clone)]
    struct Mixed(Arc<AtomicUsize>);

    impl Transport<Echo> for Mixed {
        fn send(&self, _: Encoded, exchange: Exchange) -> Opening<WireFrame> {
            self.0.fetch_add(1, Ordering::Relaxed);
            let attempt = exchange
                .extensions
                .get::<AttemptMeta>()
                .expect("attempt")
                .attempt;
            let body = if attempt == 1 {
                r#"{"type":"error","text":"first","message":"cut"}"#
            } else {
                UNARY_BODY
            };
            let frames = futures::stream::iter([Ok(WireFrame::Text(body.into()))]);
            Opening::ready(Opened::new(frames).with_request_id(Some(format!("req-{attempt}"))))
        }
    }

    let class = ProviderError::Provider("cut".into()).failure_class();
    let opens = Arc::new(AtomicUsize::new(0));
    let model = Model::new(Echo::sse_unary(), Mixed(opens.clone())).layer(
        RetryPolicy::new(1)
            .on([class])
            .with_backoff(Backoff::fixed(Duration::ZERO)),
    );
    let mut stream = model.stream(prompt()).expect("open");
    let items = stream.by_ref().collect::<Vec<_>>().await;
    assert!(matches!(
        items.as_slice(),
        [
            Ok(Item::Event(StreamEvent::Start { .. })),
            Ok(Item::Event(StreamEvent::Text { text, .. })),
            Err(ProviderError::Provider(message)),
        ] if text == "first" && message == "cut"
    ));
    let partial = stream.partial();
    assert_eq!(partial.text(), "first");
    assert_eq!(partial.provider_request_id.as_deref(), Some("req-1"));
    assert!(
        matches!(stream.finish().await, Err(ProviderError::Provider(message)) if message == "cut")
    );

    assert_eq!(opens.load(Ordering::Relaxed), 1);

    let unary = model.call(prompt()).await.expect("retry succeeds");
    assert_eq!(unary.text(), "hi there");
    assert_eq!(unary.provider_request_id.as_deref(), Some("req-2"));
    assert_eq!(unary.raw.get("text"), Some(&json!("hi there")));
}

/// A transport whose reply sends `frames`, then fails.
#[derive(Clone)]
struct Broken(Vec<&'static str>);

impl Transport<Echo> for Broken {
    fn send(&self, _payload: Encoded, _exchange: super::Exchange) -> super::Opening<WireFrame> {
        let frames = self
            .0
            .iter()
            .map(|frame| Ok(WireFrame::Text((*frame).to_owned())))
            .chain([Err(ProviderError::Response(
                "the connection dropped".to_owned(),
            ))])
            .collect::<Vec<_>>();
        super::Opening::ready(super::Opened::new(futures::stream::iter(frames)))
    }
}

/// A transport whose reply opens `opens_after` it is sent, then sends
/// `frame` `gap` later, then nothing more, without ending.
#[derive(Clone)]
struct LateOpening {
    opens_after: std::time::Duration,
    gap: std::time::Duration,
    frame: &'static str,
}

impl Transport<Echo> for LateOpening {
    fn send(&self, _payload: Encoded, _exchange: super::Exchange) -> super::Opening<WireFrame> {
        let (opens_after, gap, frame) = (self.opens_after, self.gap, self.frame);
        super::Opening::new(async move {
            tokio::time::sleep(opens_after).await;
            let frames = futures::stream::once(async move {
                tokio::time::sleep(gap).await;
                Ok(WireFrame::Text(frame.to_owned()))
            })
            .chain(futures::stream::pending());
            Ok(super::Opened::new(frames))
        })
    }
}

/// A transport whose reply sends `frames`, each `gap` after the last, then
/// sends nothing more, without ending.
#[derive(Clone)]
struct Paced {
    frames: Vec<&'static str>,
    gap: std::time::Duration,
}

impl Transport<Echo> for Paced {
    fn send(&self, _payload: Encoded, _exchange: super::Exchange) -> super::Opening<WireFrame> {
        let gap = self.gap;
        let frames = futures::stream::iter(self.frames.clone())
            .then(move |frame| async move {
                tokio::time::sleep(gap).await;
                Ok(WireFrame::Text(frame.to_owned()))
            })
            .chain(futures::stream::pending());
        super::Opening::ready(super::Opened::new(frames))
    }
}

/// A streamed reply that keeps sending within the idle timeout ends as the
/// provider ends it however long it takes; one that falls silent fails as
/// a retryable stall.
#[tokio::test]
async fn a_streamed_reply_that_falls_silent_stalls() {
    let idle = std::time::Duration::from_millis(200);
    let delta = r#"{"type":"delta","text":"hi"}"#;
    let stop = r#"{"type":"stop","usage":{"output_tokens":1}}"#;
    let steady = Paced {
        frames: vec![delta, delta, delta, delta, stop],
        gap: idle / 4,
    };
    let response = Model::new(Echo::streaming(), steady)
        .with_idle_timeout(Some(idle))
        .stream(prompt())
        .expect("the stream opens")
        .finish()
        .await;
    assert!(response.is_ok(), "a steady reply ends: {response:?}");

    let silent = Paced {
        frames: vec![delta],
        gap: idle / 4,
    };
    let stalled = Model::new(Echo::streaming(), silent)
        .with_idle_timeout(Some(idle))
        .stream(prompt())
        .expect("the stream opens")
        .finish()
        .await;
    match stalled {
        Err(error @ ProviderError::Stalled(after)) => {
            assert_eq!(after, idle);
            assert!(error.is_retryable(), "a stall is retried");
        }
        other => panic!("a silent reply stalls: {other:?}"),
    }
}

/// An event stream that sends only comments, as a provider pings while it
/// sends nothing, stalls an idle timeout after it opened, however often it
/// pings.
#[tokio::test]
async fn comments_alone_stall_a_streamed_reply() {
    let idle = std::time::Duration::from_millis(400);
    let pinging = PacedStreamingClient {
        chunks: vec![": keep-alive\n\n"; 64],
        gap: idle / 8,
    };
    let started = std::time::Instant::now();
    let stalled = Model::new(Echo::streaming(), pinging)
        .with_idle_timeout(Some(idle))
        .stream(prompt())
        .expect("the stream opens")
        .finish()
        .await;
    let took = started.elapsed();
    assert!(
        matches!(stalled, Err(ProviderError::Stalled(after)) if after == idle),
        "a reply of comments stalls: {stalled:?}"
    );
    assert!(took < idle * 2, "stalled {took:?} after it opened");
}

/// A reply that sends a frame now and then, each within the idle timeout,
/// never stalls, however long it runs in all and whatever comes between.
#[tokio::test]
async fn frames_within_the_idle_timeout_never_stall() {
    let idle = std::time::Duration::from_millis(200);
    let mut chunks = Vec::new();
    for _ in 0..6 {
        chunks.push(": keep-alive\n\n");
        chunks.push("data: {\"type\":\"delta\",\"text\":\"hi\"}\n\n");
    }
    chunks.push("data: {\"type\":\"stop\",\"usage\":{\"output_tokens\":1}}\n\n");
    let trickle = PacedStreamingClient {
        chunks,
        gap: idle / 6,
    };
    let response = Model::new(Echo::streaming(), trickle)
        .with_idle_timeout(Some(idle))
        .stream(prompt())
        .expect("the stream opens")
        .finish()
        .await;
    assert!(response.is_ok(), "a trickling reply ends: {response:?}");
}

/// A provider's heartbeats keep a reply alive, as Claude's pings do for minutes
/// while it thinks. Where a policy bounds the wait for output, they do not, and
/// the reply is sent again if the policy says so. Output keeps it alive.
#[tokio::test]
async fn heartbeats_are_no_output() {
    use std::time::Duration;
    const START: &str = "data: {\"type\":\"message_start\",\"message\":{\"id\":\"m\",\"model\":\"c\",\"usage\":{\"input_tokens\":1,\"output_tokens\":1}}}\n\n";
    const PING: &str = "data: {\"type\":\"ping\"}\n\n";
    const OPEN: &str = "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n";
    const TEXT: &str = "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n";
    const END: [&str; 2] = [
        "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n\n",
    ];
    let wait = Duration::from_millis(400);
    let gap = wait / 8;
    let run = async |middle: &[&'static str], policy: super::StallPolicy| {
        let mut chunks = vec![START];
        chunks.extend(middle);
        chunks.extend(END);
        let started = std::time::Instant::now();
        let wire = crate::providers::anthropic::AnthropicConfig::new("k").completion("c");
        let reply = Model::new(wire, PacedStreamingClient { chunks, gap })
            .layer(policy)
            .stream(prompt().max_tokens(16))
            .expect("the stream opens")
            .finish()
            .await;
        (reply.map(|reply| reply.text()), started.elapsed())
    };
    let thinking = [&[PING; 16][..], &[OPEN, TEXT]].concat();
    let idle = super::StallPolicy::new(wait);
    // The time between frames is never long.
    let (reply, _) = run(&thinking, idle).await;
    assert_eq!(reply.expect("a reply that pings"), "hi");
    let bounded = super::StallPolicy::new(wait * 10).with_output_within(wait);
    let (reply, took) = run(&thinking, bounded).await;
    assert!(matches!(reply, Err(ProviderError::Stalled(after)) if after == wait));
    assert!(took < wait * 2, "stalled after {took:?}");
    let (reply, took) = run(&thinking, bounded.with_resend_before_output(1)).await;
    assert!(matches!(reply, Err(ProviderError::Stalled(_))));
    assert!(took >= wait * 2, "sent again: {took:?}");
    // An event Rig does not model is no output either, though it is delivered.
    let unknown = [&["data: {\"type\":\"beat\"}\n\n"; 16][..], &[OPEN, TEXT]].concat();
    let (reply, _) = run(&unknown, bounded).await;
    assert!(matches!(reply, Err(ProviderError::Stalled(after)) if after == wait));
    let speaking = [&[OPEN][..], &[TEXT; 16]].concat();
    let (reply, took) = run(&speaking, bounded).await;
    assert_eq!(reply.expect("a reply that speaks"), "hi".repeat(16));
    assert!(took > wait * 2, "{took:?}");
}

/// The wait for output is the caller's: a reply that has come in full is read to
/// its end, however long the caller was away between two items.
#[tokio::test]
async fn a_slow_reader_does_not_run_out_the_wait_for_output() {
    let wait = std::time::Duration::from_millis(200);
    // The first is not modeled, and is handed over all the same. A frame that
    // delivers nothing comes before what is still to be read.
    let whole = PacedStreamingClient {
        chunks: vec![
            "data: {\"type\":\"gateway_info\"}\n\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"m\",\"model\":\"c\"}}\n\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n",
            "data: {\"type\":\"ping\"}\n\ndata: {\"type\":\"ping\"}\n\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\" there\"}}\n\n",
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
        ],
        gap: std::time::Duration::ZERO,
    };
    let wire = crate::providers::anthropic::AnthropicConfig::new("k").completion("c");
    let mut stream = Model::new(wire, whole)
        .layer(super::StallPolicy::new(wait * 50).with_output_within(wait))
        .stream(prompt().max_tokens(16))
        .expect("the stream opens");
    while let Some(item) = stream.next().await {
        assert!(item.is_ok(), "{item:?}");
        tokio::time::sleep(wait * 3 / 2).await;
    }
    let reply = stream.finish().await.expect("a whole reply");
    assert_eq!(reply.text(), "hi there");
}

/// Opening a reply and its first frame share one idle timeout: a reply that
/// opens late and sends its first frame as late again stalls.
#[tokio::test]
async fn opening_and_the_first_frame_share_the_idle_timeout() {
    let idle = std::time::Duration::from_millis(400);
    let late = LateOpening {
        opens_after: idle * 3 / 4,
        gap: idle * 3 / 4,
        frame: r#"{"type":"delta","text":"hi"}"#,
    };
    let mut stream = Model::new(Echo::streaming(), late)
        .with_idle_timeout(Some(idle))
        .stream(prompt())
        .expect("the stream opens");
    let first = stream.next().await;
    assert!(
        matches!(first, Some(Err(ProviderError::Stalled(after))) if after == idle),
        "a late first frame stalls: {first:?}"
    );
}

/// A reader that pauses between frames does not move the stall: it comes
/// the idle timeout after the last frame, however long the reader took.
#[tokio::test]
async fn a_slow_reader_stalls_an_idle_timeout_after_the_last_frame() {
    let idle = std::time::Duration::from_millis(400);
    let once = PacedStreamingClient {
        chunks: vec!["data: {\"type\":\"delta\",\"text\":\"hi\"}\n\n"],
        gap: std::time::Duration::ZERO,
    };
    let mut stream = Model::new(Echo::streaming(), once)
        .with_idle_timeout(Some(idle))
        .stream(prompt())
        .expect("the stream opens");
    let started = std::time::Instant::now();
    assert!(
        matches!(stream.next().await, Some(Ok(_))),
        "the delta comes"
    );
    tokio::time::sleep(idle * 3 / 4).await;
    let mut last = None;
    while let Some(item) = stream.next().await {
        last = Some(item);
    }
    let took = started.elapsed();
    assert!(
        matches!(last, Some(Err(ProviderError::Stalled(_)))),
        "a silent reply stalls: {last:?}"
    );
    // The frame came at once, so the stall is due at about 400 ms; timing
    // from when the reader came back would take 700 ms.
    assert!(took < idle + idle / 2, "stalled {took:?} after the frame");
}

/// An idle timeout longer than a browser's timer takes waits indefinitely,
/// where a browser would otherwise fire it at once.
#[tokio::test]
async fn an_idle_timeout_past_the_timer_waits_indefinitely() {
    let delta = r#"{"type":"delta","text":"hi"}"#;
    let stop = r#"{"type":"stop","usage":{"output_tokens":1}}"#;
    let steady = Paced {
        frames: vec![delta, stop],
        gap: std::time::Duration::from_millis(10),
    };
    let response = Model::new(Echo::streaming(), steady)
        .with_idle_timeout(Some(std::time::Duration::MAX))
        .stream(prompt())
        .expect("the stream opens")
        .finish()
        .await;
    assert!(response.is_ok(), "the reply ends: {response:?}");
}

/// A streamed reply that never opens stalls too.
#[tokio::test]
async fn a_reply_that_never_opens_stalls() {
    let idle = std::time::Duration::from_millis(100);
    let stalled = match Model::new(Echo::streaming(), SilentStreamingClient)
        .with_idle_timeout(Some(idle))
        .stream(prompt())
    {
        Ok(stream) => stream.finish().await,
        Err(error) => Err(error),
    };
    assert!(
        matches!(stalled, Err(ProviderError::Stalled(after)) if after == idle),
        "a reply that never opens stalls: {stalled:?}"
    );
}

/// A streamed reply's `raw` is what its reassembler rebuilt: the whole
/// document at the provider's end, and the document so far on a stream cut
/// short or failed by its transport, which `partial()` then carries.
#[tokio::test]
async fn a_streamed_reply_records_its_document_whole_cut_or_failed() {
    let delta = r#"{"type":"delta","text":"hi "}"#;
    let whole = MockStreamingClient {
        sse_bytes: Bytes::from(format!(
            "data: {delta}\n\ndata: {{\"type\":\"delta\",\"text\":\"there\"}}\n\n\
             data: {{\"type\":\"stop\",\"usage\":{{\"output_tokens\":3}}}}\n\n"
        )),
    };
    let response = Model::new(Echo::streaming(), whole)
        .stream(prompt())
        .expect("the stream opens")
        .finish()
        .await
        .expect("the reply ends");
    assert_eq!(
        response.raw,
        serde_json::from_str::<serde_json::Value>(UNARY_BODY).expect("the unary body is JSON"),
        "the stream rebuilds the unary document"
    );

    let so_far = json!({"type": "message", "text": "hi "});
    let cut = MockStreamingClient {
        sse_bytes: Bytes::from(format!("data: {delta}\n\n")),
    };
    let mut stream = Model::new(Echo::streaming(), cut)
        .stream(prompt())
        .expect("the stream opens");
    while stream.next().await.is_some() {}
    assert_eq!(
        stream.partial().raw,
        so_far,
        "a cut stream keeps the document so far"
    );

    let mut stream = Model::new(Echo::streaming(), Broken(vec![delta]))
        .stream(prompt())
        .expect("the stream opens");
    let items: Vec<_> = (&mut stream).collect().await;
    assert!(
        items.last().is_some_and(Result::is_err),
        "the transport failure ends the stream: {items:?}"
    );
    assert_eq!(
        stream.partial().raw,
        so_far,
        "a failed stream keeps the document so far"
    );
}

/// A caller that stops polling leaves the reassembler unfinished, so the
/// reply records no `raw`.
#[tokio::test]
async fn a_stream_the_caller_stopped_polling_records_no_raw() {
    let http = MockStreamingClient {
        sse_bytes: Bytes::from_static(
            b"data: {\"type\":\"delta\",\"text\":\"hi \"}\n\n\
              data: {\"type\":\"delta\",\"text\":\"there\"}\n\n",
        ),
    };
    let mut stream = Model::new(Echo::streaming(), http)
        .stream(prompt())
        .expect("the stream opens");
    let _first = stream.next().await;
    assert!(stream.partial().raw.is_null());
}

/// A tool call whose input is not JSON never fails the reply: the call is
/// kept with its raw text, in both modes.
#[tokio::test]
async fn a_malformed_tool_input_is_kept_with_its_raw_text() {
    let http = RecordingHttpClient::new(
        r#"{"type":"tool","name":"add","arguments":"{not json","usage":{"output_tokens":1}}"#,
    );
    let response = call(&Echo::unary(), &http, prompt())
        .await
        .expect("a malformed call does not fail the reply");
    let call_of = |response: &crate::completion::CompletionResponse| {
        response
            .tool_calls()
            .map(|call| {
                (
                    call.function.arguments_value(),
                    call.function.invalid_arguments.clone(),
                )
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(
        call_of(&response),
        [(serde_json::json!({}), Some("{not json".to_owned()))]
    );

    let http = MockStreamingClient {
        sse_bytes: Bytes::from_static(
            b"data: {\"type\":\"tool\",\"name\":\"add\",\"arguments\":\"{not json\"}\n\n\
              data: {\"type\":\"stop\",\"usage\":{\"output_tokens\":1}}\n\n",
        ),
    };
    let streamed = Model::new(Echo::streaming(), http)
        .stream(prompt())
        .expect("the stream opens")
        .finish()
        .await
        .expect("a malformed call does not fail the stream");
    assert_eq!(call_of(&streamed), call_of(&response));
}

/// A reply's usage is the usage the decoder normalized into its end,
/// unary or streamed.
#[tokio::test]
async fn a_reply_reports_its_finish_usage() {
    let streamed = MockStreamingClient {
        sse_bytes: Bytes::from_static(
            b"data: {\"type\":\"delta\",\"text\":\"hi\"}\n\n\
              data: {\"type\":\"stop\",\"usage\":{\"output_tokens\":3}}\n\n",
        ),
    };
    for usage in [
        reply_usage(
            Echo::unary(),
            RecordingHttpClient::new(UNARY_BODY),
            Mode::Unary,
        )
        .await,
        reply_usage(Echo::streaming(), streamed, Mode::Streaming).await,
    ] {
        assert_eq!(usage.output_tokens, Some(3), "{usage:?}");
    }
}

// ── paging ─────────────────────────────────────────────────────────────

// ── telemetry ──────────────────────────────────────────────────────────

#[tokio::test]
async fn the_driver_records_the_folded_responses_metadata() {
    use tracing::subscriber::with_default;

    let capture = TraceCapture::default();
    let bound = Model::new(Echo::unary(), RecordingHttpClient::new(UNARY_BODY));
    let response = with_default(capture.subscriber(), || {
        futures::executor::block_on(bound.call(prompt()))
    })
    .expect("the reply decodes");
    assert_eq!(response.model(), Some("echo-1"));
    assert!(
        capture
            .values_of("gen_ai.response.model")
            .contains(&json!("echo-1")),
        "expected the response model on the span"
    );
    assert!(
        !capture.values_of("gen_ai.usage.output_tokens").is_empty(),
        "expected usage on the span"
    );
}

/// Provider options keep their pointers sorted, so two that differ only in
/// the order they were written are equal, list their fields alike, and the
/// adapter's last answer holds for both.
#[test]
fn a_served_check_is_kept_for_options_written_in_another_order() {
    use crate::completion::ProviderOptions;
    use crate::effect::EffectKind;
    use crate::serve::{Serve, adapters::ModelAdapter};

    let options = |shared: serde_json::Value| -> ProviderOptions {
        serde_json::from_value(json!({"echo": {"*": shared}})).expect("pointers to values")
    };
    let model = || Model::new(Echo::unary(), RecordingHttpClient::new(UNARY_BODY));
    let left_out = |adapter: &ModelAdapter<Completion>, options: &ProviderOptions| {
        let kind = EffectKind::Completion {
            request: prompt().provider_options(options.clone()).into(),
            stream: false,
        };
        let refused = adapter.check(&kind);
        let names = refused.iter().map(|refusal| refusal.option.to_string());
        names.collect::<Vec<_>>()
    };
    let fresh =
        |options: &ProviderOptions| left_out(&ModelAdapter::new("echo/echo-1", model()), options);

    let forward = options(json!({"/alpha": 1, "/omega": 2}));
    let reversed = options(json!({"/omega": 2, "/alpha": 1}));
    assert_eq!(forward, reversed);

    let adapter = ModelAdapter::new("echo/echo-1", model());
    assert_eq!(
        left_out(&adapter, &forward),
        ["echo.*.alpha", "echo.*.omega"]
    );
    assert_eq!(left_out(&adapter, &reversed), fresh(&reversed));
    assert_eq!(fresh(&reversed), ["echo.*.alpha", "echo.*.omega"]);
    // Options that change are checked again.
    assert_eq!(
        left_out(&adapter, &options(json!({"/omega": 2}))),
        ["echo.*.omega"]
    );
    assert!(left_out(&adapter, &ProviderOptions::new()).is_empty());
}

#[test]
fn a_call_logs_an_unknown_finish_reason_once_with_whether_the_request_accepts_it() {
    use crate::providers::openai::wire::{OPENAI, OpenAIConfig};

    const REPLY: &str = r#"{"id":"c","object":"chat.completion","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"weird"}]}"#;
    for accept in [false, true] {
        let capture = TraceCapture::default();
        let wire = OpenAIConfig::with_key(&OPENAI, "key").chat("m");
        let model = Model::new(wire, RecordingHttpClient::new(REPLY));
        let request = prompt().accept_unknown_finish_reasons(accept);
        let reply = tracing::subscriber::with_default(capture.subscriber(), || {
            futures::executor::block_on(model.call(request))
        });
        let warnings = capture.warnings();
        let unknown = "the provider ended the reply with an unknown finish reason";
        let said = [unknown, "reason=weird", &format!("accepted={accept}")];
        let told = |warning: &String| said.iter().all(|said| warning.contains(said));
        assert!(
            reply.is_ok() && warnings.len() == 1 && warnings.iter().all(told),
            "{warnings:?}"
        );
    }
}

/// A streamed embedding records its response on the span when it
/// finishes, as a call does.
#[test]
fn a_streamed_embedding_records_its_response_on_the_span() {
    use tracing::subscriber::with_default;

    const REPLY: &str = r#"{"object":"list","model":"text-embedding-3-small","data":[{"object":"embedding","index":0,"embedding":[0.1]}],"usage":{"prompt_tokens":2,"total_tokens":2}}"#;
    let capture = TraceCapture::default();
    let wire = crate::providers::openai::wire::Embeddings::new(
        crate::providers::openai::wire::OpenAIConfig::new("sk-test"),
        "text-embedding-3-small",
        None,
    );
    let model = Model::new(
        wire,
        SequencedHttpClient::new([MockHttpResponse::success(REPLY)]),
    );
    with_default(capture.subscriber(), || {
        let stream = model
            .stream(vec!["a".to_owned()])
            .expect("the embedding opens");
        futures::executor::block_on(stream.finish()).expect("the reply folds")
    });
    assert!(
        capture
            .values_of("gen_ai.response.model")
            .contains(&json!("text-embedding-3-small")),
        "expected the response model on the span"
    );
}

/// The text a folded response carries, for the assertions below.
fn text_of(response: &crate::completion::CompletionResponse) -> Option<&str> {
    response.choice.first().and_then(|block| match block {
        crate::message::AssistantContent::Text(text) => Some(text.text.as_str()),
        _ => None,
    })
}

/// A stream opens one byte-body request. A wire that encodes a multipart
/// body for a stream fails before anything is sent, as a request that could
/// not be built: the stream's only item.
#[test]
fn a_stream_the_driver_cannot_send_is_a_request_failure() {
    #[derive(Clone, Debug)]
    struct Multipart;
    impl crate::completion::ReplayTarget for Multipart {
        fn map_option(
            &self,
            _request: &crate::completion::CompletionRequest,
            option: crate::completion::options::SetOption<'_>,
        ) -> crate::completion::options::Mapping {
            crate::test_utils::refuse_options(option)
        }

        fn api(&self) -> crate::message::Api {
            crate::message::Api::from_static("echo.chat")
        }
        fn provider(&self) -> &str {
            "echo"
        }
        fn model(&self) -> &str {
            ""
        }

        fn accepts(&self, _model: &str) -> crate::completion::Accepts {
            crate::completion::Accepts::ALL
        }
    }
    impl Wire for Multipart {
        type Op = Completion;
        type Payload = Encoded;
        type Frame = WireFrame;
        fn describe(&self) -> Descriptor<'_> {
            Descriptor::new("echo").replay(self)
        }
        fn encode(&self, _request: CompletionRequest, _mode: Mode) -> Result<Encoded, EncodeError> {
            let request = http::Request::post("https://echo.invalid/a")
                .body(Body::Multipart(crate::http_client::MultipartForm::new()))?;
            Ok(Encoded::new(request, Framing::Sse))
        }
        fn decoder(&self) -> Reader<Self::Op, Self::Frame> {
            Reader::new(EchoDecoder, EchoDocument::default)
        }
    }

    let http = crate::test_utils::RecordingHttpClient::new("");
    let items: Vec<_> = futures::executor::block_on(
        stream(&Multipart, &http, prompt())
            .expect("the request encodes")
            .collect::<Vec<_>>(),
    );
    let [Err(error)] = items.as_slice() else {
        panic!("the failure is the stream's only item: {items:?}");
    };
    assert_eq!(
        error.to_string(),
        "RequestError: a multipart request cannot open a streamed reply"
    );
    assert_eq!(error.kind(), crate::error::ErrorKind::Request);
    assert!(!error.is_retryable());
    assert!(http.requests().is_empty(), "nothing was sent");
}

// ── request validation ─────────────────────────────────────────────────

// ── unfinished calls ───────────────────────────────────────────────────

/// The ids of the calls whose `End` was read before the stream said how
/// the reply ended, and the ids of the reply's unfinished calls, for a
/// reply on `wire` whose frames `chunks` each arrive in a read of their
/// own.
async fn calls_ended_before_the_end<W>(
    wire: W,
    chunks: Vec<&'static str>,
) -> (Vec<CallId>, Vec<CallId>)
where
    W: Wire<Op = Completion, Payload = crate::wire::Encoded, Frame = WireFrame> + 'static,
{
    let paced = PacedStreamingClient {
        chunks,
        gap: std::time::Duration::from_millis(5),
    };
    let mut stream = Model::new(wire, paced)
        .stream(prompt())
        .expect("the stream opens");
    let mut early = Vec::new();
    while let Some(item) = stream.next().await {
        if let Ok(crate::streaming::Item::Event(crate::streaming::StreamEvent::End {
            content: crate::message::AssistantContent::ToolCall(call),
            ..
        })) = item
            && stream.partial().finish_reason().is_none()
        {
            early.push(call.id);
        }
    }
    let unfinished = stream
        .partial()
        .unfinished_calls()
        .map(|call| call.id.clone())
        .collect();
    (early, unfinished)
}

/// On every wire, an unfinished call's end comes with the reply's end:
/// whoever reads the call's end can read how the reply ended, though each
/// frame arrives in a read of its own. Responses states a cut call done
/// (`status: incomplete`) a frame before the reply ends; Anthropic and Chat
/// leave it to the reply's end.
#[tokio::test]
async fn an_unfinished_calls_end_comes_with_the_replys_end() {
    use crate::providers::anthropic::AnthropicConfig;
    use crate::providers::openai::wire::{OPENAI, OpenAIConfig};

    let responses = vec![
        "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"object\":\"response\",\"status\":\"in_progress\",\"model\":\"gpt-5.4\",\"output\":[]}}\n\n",
        "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_1\",\"name\":\"add\",\"arguments\":\"\",\"status\":\"in_progress\"}}\n\n",
        "event: response.function_call_arguments.delta\ndata: {\"type\":\"response.function_call_arguments.delta\",\"output_index\":0,\"item_id\":\"fc_1\",\"delta\":\"{\\\"x\\\":481\"}\n\n",
        "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_1\",\"name\":\"add\",\"arguments\":\"{\\\"x\\\":481\",\"status\":\"incomplete\"}}\n\n",
        "event: response.incomplete\ndata: {\"type\":\"response.incomplete\",\"response\":{\"id\":\"resp_1\",\"object\":\"response\",\"status\":\"incomplete\",\"model\":\"gpt-5.4\",\"incomplete_details\":{\"reason\":\"max_output_tokens\"},\"output\":[{\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_1\",\"name\":\"add\",\"arguments\":\"{\\\"x\\\":481\",\"status\":\"incomplete\"}]}}\n\n",
    ];
    let anthropic = vec![
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-sonnet-4-6\",\"content\":[],\"stop_reason\":null,\"usage\":{\"input_tokens\":3,\"output_tokens\":1}}}\n\n",
        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"add\",\"input\":{}}}\n\n",
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"x\\\":481\"}}\n\n",
        "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"},\"usage\":{\"output_tokens\":16}}\n\n",
        "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
    ];
    let chat = vec![
        "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"add\",\"arguments\":\"{\\\"x\\\":481\"}}]},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"length\"}]}\n\n",
        "data: [DONE]\n\n",
    ];
    let cases = [
        (
            "responses",
            calls_ended_before_the_end(
                OpenAIConfig::with_key(&OPENAI, "key").responses("gpt-5.4"),
                responses,
            )
            .await,
        ),
        (
            "anthropic",
            calls_ended_before_the_end(
                AnthropicConfig::new("key").completion("claude-sonnet-4-6"),
                anthropic,
            )
            .await,
        ),
        (
            "chat",
            calls_ended_before_the_end(OpenAIConfig::with_key(&OPENAI, "key").chat("m"), chat)
                .await,
        ),
    ];
    for (wire, (early, unfinished)) in cases {
        assert_eq!(unfinished.len(), 1, "{wire}: the cut call is unfinished");
        let early_unfinished: Vec<&CallId> =
            early.iter().filter(|id| unfinished.contains(id)).collect();
        assert!(
            early_unfinished.is_empty(),
            "{wire}: an unfinished call ended before the reply did: {early_unfinished:?}"
        );
    }
}

#[tokio::test]
async fn a_streamed_reply_with_another_2xx_status_is_read() {
    for status in [http::StatusCode::OK, http::StatusCode::ACCEPTED] {
        let http = NonSuccessStreamingClient {
            status,
            headers: http::HeaderMap::new(),
            body: Bytes::from_static(
                b"data: {\"type\":\"delta\",\"text\":\"hi\"}\n\ndata: {\"type\":\"stop\",\"usage\":{\"output_tokens\":1}}\n\n",
            ),
        };
        let response = stream(&Echo::streaming().relaxed(), &http, prompt())
            .expect("the stream opens")
            .finish()
            .await;
        assert_eq!(
            response.as_ref().ok().and_then(text_of),
            Some("hi"),
            "status {status}: {response:?}"
        );
    }
}

#[test]
fn a_rejected_unary_batch_leaves_no_visible_suffix() {
    use crate::operation::ModelListing;
    use crate::streaming::Item;
    use crate::wire::State;

    let mut state = State::<ModelListing>::new(Default::default());
    let mut items = [
        Err(ProviderError::from_provider_body("first")),
        Ok(Item::Unknown(json!("later").into())),
    ]
    .into();
    let error = state.drain(&mut items, None).expect_err("queued failure");
    assert_eq!(error.provider_response_body(), Some("first"));
    assert!(items.is_empty(), "a failed attempt exposed its suffix");
}
