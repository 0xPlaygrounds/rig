//! The driver's own tests, over a fake wire and a fake socket.
//!
//! These are the tests that used to live per provider or in
//! `http_client/sse/tests.rs`: the non-success funnel's four cells, the
//! connect-error-is-the-only-item rule, paging, and the property the whole
//! model exists for: a unary reply and a streamed reply of the same content
//! fold to the same response.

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
use crate::wire::{Body, Decoder, Descriptor, Encoded, Mode, Out, Wire, WireEvent, WireFrame};

/// Fold one reply of `wire` over `http`.
pub(crate) async fn call<W, H>(
    wire: &W,
    http: &H,
    request: <W::Op as crate::wire::Operation>::Request,
) -> Result<<W::Op as crate::wire::Operation>::Response, ProviderError>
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
    request: <W::Op as crate::wire::Operation>::Request,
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
}

impl Echo {
    fn unary() -> Self {
        Self {
            framing: Framing::Whole,
            request_id_header: Some("request-id"),
            relaxed_content_type: false,
        }
    }

    fn streaming() -> Self {
        Self {
            framing: Framing::Sse,
            request_id_header: Some("request-id"),
            relaxed_content_type: false,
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
    Error { message: String },
    /// The provider's end and a failure in one frame: the decoder writes the
    /// end, then returns the failure from the same step.
    EndThenError { message: String },
}

#[derive(Clone, Copy, serde::Deserialize)]
struct Usage {
    output_tokens: u64,
}

#[derive(Default)]
struct EchoDecoder;

impl Decoder<Completion> for EchoDecoder {
    type Event = Frame;
    type Document = EchoDocument;

    fn classify(&self, frame: WireFrame) -> WireEvent<Self::Event> {
        crate::providers::internal::wire::classify_tagged_frame(&frame.as_str(), "type", |kind| {
            matches!(
                kind,
                "message" | "delta" | "stop" | "tool" | "error" | "end_then_error"
            )
        })
    }

    fn decode<'id>(
        &mut self,
        event: Frame,
        mut out: Out<'id, Completion>,
    ) -> Result<(), ProviderError> {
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
            Frame::Error { message } => return Err(ProviderError::Provider(message)),
            Frame::EndThenError { message } => {
                self.end(out, Usage { output_tokens: 1 })?;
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
        Ok(())
    }
}

impl EchoDecoder {
    fn end(&mut self, mut out: Out<'_, Completion>, usage: Usage) -> Result<(), ProviderError> {
        out.end_run()?;
        out.end(Finish {
            usage: crate::completion::Usage {
                output_tokens: Some(usage.output_tokens),
                ..crate::completion::Usage::default()
            },
            model: Some("echo-1".to_owned()),
            ..Finish::default()
        });
        Ok(())
    }
}

impl crate::completion::ReplayTarget for Echo {
    fn map_options(
        &self,
        _request: &crate::completion::CompletionRequest,
        fields: crate::completion::options::OptionFields<'_>,
    ) -> crate::completion::options::OptionMap {
        crate::test_utils::refuse_options(fields)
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

impl crate::wire::document::Serves<Completion> for EchoDocument {}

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
            Frame::Error { .. } | Frame::EndThenError { .. } => {}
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
        let body = serde_json::to_vec(&serde_json::json!({
            "messages": request.chat_history.len(),
        }))?;
        let request =
            http::Request::post("https://echo.invalid/v1/messages").body(Body::Bytes(body))?;
        let encoded =
            Encoded::new(request, self.framing).with_request_id_header(self.request_id_header);
        Ok(if self.relaxed_content_type {
            encoded.with_relaxed_content_type()
        } else {
            encoded
        })
    }

    fn decoder(
        &self,
    ) -> impl Decoder<Self::Op, Self::Frame> + crate::wasm_compat::WasmCompatSend + use<> {
        EchoDecoder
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

impl<W: Wire<Payload = Encoded, Frame = WireFrame>> Transport<W> for Paced {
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
/// provider ends it however long it takes, and however long it was held
/// before it was first polled; one that falls silent fails as a retryable
/// stall.
#[tokio::test]
async fn a_streamed_reply_that_falls_silent_stalls() {
    let idle = std::time::Duration::from_millis(200);
    let delta = r#"{"type":"delta","text":"hi"}"#;
    let stop = r#"{"type":"stop","usage":{"output_tokens":1}}"#;
    let steady = Paced {
        frames: vec![delta, delta, delta, delta, stop],
        gap: idle / 4,
    };
    let stream = Model::new(Echo::streaming(), steady)
        .with_idle_timeout(Some(idle))
        .stream(prompt())
        .expect("the stream opens");
    tokio::time::sleep(idle * 2).await;
    let response = stream.finish().await;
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

/// A streamed embedding records its response on the span when it
/// finishes, as a call does.
#[test]
fn a_streamed_embedding_records_its_response_on_the_span() {
    use tracing::subscriber::with_default;

    const REPLY: &str = r#"{"object":"list","model":"text-embedding-3-small","data":[{"object":"embedding","index":0,"embedding":[0.1]}],"usage":{"prompt_tokens":2,"total_tokens":2}}"#;
    let capture = TraceCapture::default();
    let wire = crate::providers::openai::wire::OpenAIConfig::new("sk-test")
        .embedding("text-embedding-3-small", None);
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
        fn map_options(
            &self,
            _request: &crate::completion::CompletionRequest,
            fields: crate::completion::options::OptionFields<'_>,
        ) -> crate::completion::options::OptionMap {
            crate::test_utils::refuse_options(fields)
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
        fn decoder(
            &self,
        ) -> impl Decoder<Self::Op, Self::Frame> + crate::wasm_compat::WasmCompatSend + use<>
        {
            EchoDecoder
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

// ── one-shot document endpoints ────────────────────────────────────────

/// An embedding reply with a field no wire models.
const EMBEDDING_REPLY: &str = r#"{"object":"list","model":"text-embedding-3-small","data":[{"object":"embedding","index":0,"embedding":[0.5]}],"usage":{"prompt_tokens":2,"total_tokens":2},"vendor_note":"kept"}"#;

/// The OpenAI embedding wire over `replies`, one per call.
fn embedding_model(
    replies: impl IntoIterator<Item = MockHttpResponse>,
) -> Model<crate::providers::openai::wire::Embeddings, SequencedHttpClient> {
    let wire = crate::providers::openai::wire::OpenAIConfig::new("sk-test")
        .embedding("text-embedding-3-small", None);
    Model::new(wire, SequencedHttpClient::new(replies))
}

fn with_request_id(id: &'static str) -> http::HeaderMap {
    let mut headers = http::HeaderMap::new();
    headers.insert("x-request-id", http::HeaderValue::from_static(id));
    headers
}

/// A unary reply is the typed end value, stamped with the provider and the
/// request id read from the wire's header, with its usage, and its `raw` is
/// the provider's whole body, fields the wire does not model included. A
/// rejected reply's error carries its status, headers and request id.
#[tokio::test]
async fn a_unary_reply_is_stamped_with_its_provider_request_id_and_whole_body() -> anyhow::Result<()>
{
    let model = embedding_model([
        MockHttpResponse::SuccessWithHeaders(
            Bytes::from_static(EMBEDDING_REPLY.as_bytes()),
            with_request_id("req_ok"),
        ),
        MockHttpResponse::ErrorResponseWithHeaders(
            http::StatusCode::BAD_REQUEST,
            Bytes::from_static(b"{\"error\":{\"message\":\"no\"}}"),
            with_request_id("req_refused"),
        ),
    ]);
    let response = model.call(vec!["a".to_owned()]).await?;
    let vectors: Vec<_> = response.embeddings.iter().map(|e| e.vec.clone()).collect();
    anyhow::ensure!(vectors == [vec![0.5]], "the typed end value: {vectors:?}");
    anyhow::ensure!(response.provider == "openai", "{}", response.provider);
    anyhow::ensure!(
        response.usage.input_tokens == Some(2),
        "{:?}",
        response.usage
    );
    anyhow::ensure!(
        response.provider_request_id.as_deref() == Some("req_ok"),
        "{:?}",
        response.provider_request_id
    );
    anyhow::ensure!(
        response.raw == serde_json::from_str::<serde_json::Value>(EMBEDDING_REPLY)?,
        "raw is the whole body: {}",
        response.raw
    );

    let Err(error) = model.call(vec!["a".to_owned()]).await else {
        anyhow::bail!("a 400 is an error");
    };
    anyhow::ensure!(
        error.provider_request_id() == Some("req_refused"),
        "the error keeps the request id: {error:?}"
    );
    anyhow::ensure!(
        error.provider_response_status() == Some(http::StatusCode::BAD_REQUEST),
        "{error:?}"
    );
    anyhow::ensure!(
        error
            .provider_response_headers()
            .is_some_and(|headers| headers.contains_key("x-request-id")),
        "the error keeps the reply's headers: {error:?}"
    );
    Ok(())
}

/// Streaming a unary operation yields no item, then folds to the response
/// a call returns.
#[tokio::test]
async fn streaming_a_unary_operation_yields_nothing_then_the_response() -> anyhow::Result<()> {
    let model = embedding_model([MockHttpResponse::success(EMBEDDING_REPLY)]);
    let mut stream = model.stream(vec!["a".to_owned()])?;
    let items: Vec<_> = (&mut stream).collect().await;
    anyhow::ensure!(items.is_empty(), "no events: {items:?}");
    let response = stream.finish().await?;
    anyhow::ensure!(response.embeddings.len() == 1, "{response:?}");
    anyhow::ensure!(
        response.raw.get("vendor_note") == Some(&json!("kept")),
        "{}",
        response.raw
    );
    Ok(())
}

/// A modality call opens its own telemetry span and records the stamped
/// response on it: the model and usage the reply reported.
#[test]
fn a_unary_embedding_records_its_model_and_usage_on_its_span() -> anyhow::Result<()> {
    use tracing::subscriber::with_default;

    let capture = TraceCapture::default();
    let model = embedding_model([MockHttpResponse::success(EMBEDDING_REPLY)]);
    with_default(capture.subscriber(), || {
        futures::executor::block_on(model.call(vec!["a".to_owned()]))
    })?;
    anyhow::ensure!(
        capture
            .values_of("gen_ai.operation.name")
            .contains(&json!("embeddings")),
        "the call has an embeddings span"
    );
    anyhow::ensure!(
        capture
            .values_of("gen_ai.response.model")
            .contains(&json!("text-embedding-3-small")),
        "the response model is on the span"
    );
    anyhow::ensure!(
        capture
            .values_of("gen_ai.usage.input_tokens")
            .contains(&json!(2)),
        "the usage is on the span: {:?}",
        capture.values_of("gen_ai.usage.input_tokens")
    );
    Ok(())
}

/// Stamping normalizes empty reported model and response id to `None` before
/// the operation traces them on the telemetry span, while keeping usage.
#[test]
fn a_modality_reply_normalizes_empty_model_and_id_before_recording_on_its_span()
-> anyhow::Result<()> {
    #[derive(Clone)]
    struct EmptyMeta;
    impl Transport<super::Local<crate::operation::Rerank>> for EmptyMeta {
        fn send(
            &self,
            _: crate::operation::RerankRequest,
            _: super::Exchange,
        ) -> super::Opening<super::Step<crate::operation::Rerank>> {
            let mut res = crate::rerank::RerankResponse::new(Vec::new());
            (res.model, res.response_id, res.usage.input_tokens) =
                (Some(String::new()), Some(String::new()), Some(7));
            super::Opening::ready(super::Opened::new(futures::stream::iter([Ok(
                super::Step::End(res),
            )])))
        }
    }

    let capture = TraceCapture::default();
    let model = Model::new(
        super::Local::<crate::operation::Rerank>::new("stub"),
        EmptyMeta,
    );
    let req = crate::operation::RerankRequest {
        query: "q".into(),
        documents: Vec::new(),
    };
    let response = tracing::subscriber::with_default(capture.subscriber(), || {
        futures::executor::block_on(model.call(req))
    })?;
    anyhow::ensure!(capture.values_of("gen_ai.response.model").is_empty());
    anyhow::ensure!(capture.values_of("gen_ai.response.id").is_empty());
    anyhow::ensure!(capture.values_of("gen_ai.usage.input_tokens") == [json!(7)]);
    anyhow::ensure!(response.model.is_none() && response.response_id.is_none());
    Ok(())
}

/// A request the operation refuses while preparing fails before anything
/// is sent, on both paths.
#[tokio::test]
async fn a_request_prepare_refuses_is_never_sent() -> anyhow::Result<()> {
    let http = RecordingHttpClient::new(UNARY_BODY);
    let model = Model::new(Echo::unary(), http.clone());
    let mut empty = prompt();
    empty.chat_history = Vec::new();
    let called = model.call(empty.clone()).await;
    anyhow::ensure!(called.is_err(), "the call is refused: {called:?}");
    anyhow::ensure!(model.stream(empty).is_err(), "the stream is refused");
    anyhow::ensure!(http.requests().is_empty(), "nothing was sent");
    Ok(())
}

// ── free-event operations ──────────────────────────────────────────────

/// An operation whose events the runtime builds itself: a count's ticks.
struct Ticks;

#[derive(Default)]
struct Ticked(Vec<u32>);

impl crate::wire::Operation for Ticks {
    type Request = u32;
    type Event = u32;
    type End = ();
    type Response = Vec<u32>;
    type Fold = Ticked;
    type Emit = crate::wire::Free;

    fn fold(_request: &u32, _call: &mut crate::wire::Call<'_>) -> Ticked {
        Ticked::default()
    }
}

impl crate::wire::Fold<Ticks> for Ticked {
    fn absorb(&mut self, tick: &u32) -> Result<(), ProviderError> {
        self.0.push(*tick);
        Ok(())
    }

    fn finish(self, _end: (), _reply: crate::wire::Reply) -> Result<Vec<u32>, ProviderError> {
        Ok(self.0)
    }
}

/// The in-process runtime: one event per tick, then the end.
#[derive(Clone)]
struct Counter;

impl Transport<super::Local<Ticks>> for Counter {
    fn send(&self, count: u32, _exchange: super::Exchange) -> super::Opening<super::Step<Ticks>> {
        let steps = (0..count)
            .map(|tick| Ok(super::Step::Event(tick)))
            .chain([Ok(super::Step::End(()))]);
        super::Opening::ready(super::Opened::new(futures::stream::iter(steps)))
    }
}

/// A free-event operation's runtime writes its own events: the stream
/// yields each one in order and the call folds the same events.
#[tokio::test]
async fn a_local_runtime_streams_the_events_it_builds() -> anyhow::Result<()> {
    let model = Model::new(super::Local::<Ticks>::new("counter"), Counter);
    let mut events = Vec::new();
    let mut stream = model.stream(3_u32)?;
    while let Some(item) = stream.next().await {
        if let crate::streaming::Item::Event(tick) = item? {
            events.push(tick);
        }
    }
    anyhow::ensure!(events == [0, 1, 2], "{events:?}");
    anyhow::ensure!(stream.finish().await? == [0, 1, 2]);
    anyhow::ensure!(model.call(3_u32).await? == [0, 1, 2]);
    Ok(())
}

/// The two ends the whole-or-cut test leaves out finalize the reply as the
/// others do: a stall and a decoder's error each keep the document so far.
#[tokio::test]
async fn a_stalled_or_rejected_stream_keeps_its_document_so_far() -> anyhow::Result<()> {
    let delta = r#"{"type":"delta","text":"hi "}"#;
    let so_far = json!({"type": "message", "text": "hi "});
    let idle = std::time::Duration::from_millis(100);
    let silent = Paced {
        frames: vec![delta],
        gap: idle / 4,
    };
    let rejected = MockStreamingClient {
        sse_bytes: Bytes::from(format!(
            "data: {delta}\n\ndata: {{\"type\":\"error\",\"message\":\"boom\"}}\n\n"
        )),
    };
    let mut stalled = Model::new(Echo::streaming(), silent)
        .with_idle_timeout(Some(idle))
        .stream(prompt())?;
    let mut failed = Model::new(Echo::streaming(), rejected).stream(prompt())?;
    for (end, stream) in [("stall", &mut stalled), ("decoder error", &mut failed)] {
        let items: Vec<_> = (&mut *stream).collect().await;
        anyhow::ensure!(
            items.last().is_some_and(Result::is_err),
            "the {end} ends the stream: {items:?}"
        );
        anyhow::ensure!(
            stream.partial().raw == so_far,
            "the {end} keeps the document so far: {}",
            stream.partial().raw
        );
    }
    Ok(())
}

/// An embedding reply pairs its vectors with the inputs in order; a reply
/// with another vector count, or a width the caller did not declare, is an
/// error.
#[tokio::test]
async fn embeddings_pair_inputs_in_order_and_check_count_and_width() -> anyhow::Result<()> {
    let two = r#"{"object":"list","model":"m","data":[{"object":"embedding","index":0,"embedding":[0.1,0.1]},{"object":"embedding","index":1,"embedding":[0.2,0.2]}],"usage":{"prompt_tokens":2,"total_tokens":2}}"#;
    let texts = || vec!["first".to_owned(), "second".to_owned()];
    let response = embedding_model([MockHttpResponse::success(two)])
        .call(texts())
        .await?;
    let pairs: Vec<_> = response
        .embeddings
        .iter()
        .map(|embedding| (embedding.document.as_str(), embedding.vec.first().copied()))
        .collect();
    anyhow::ensure!(
        pairs == [("first", Some(0.1)), ("second", Some(0.2))],
        "{pairs:?}"
    );

    let short = embedding_model([MockHttpResponse::success(EMBEDDING_REPLY)])
        .call(texts())
        .await;
    anyhow::ensure!(short.is_err(), "one vector for two texts: {short:?}");

    let wire = crate::providers::openai::wire::OpenAIConfig::new("sk-test")
        .embedding("text-embedding-3-small", Some(3));
    let wide = Model::new(
        wire,
        SequencedHttpClient::new([MockHttpResponse::success(two)]),
    )
    .call(texts())
    .await;
    anyhow::ensure!(
        matches!(
            wide,
            Err(ProviderError::MismatchedDimensions {
                requested: 3,
                returned: 2,
                ..
            })
        ),
        "{wide:?}"
    );
    Ok(())
}

mod reading;
mod terminal;
