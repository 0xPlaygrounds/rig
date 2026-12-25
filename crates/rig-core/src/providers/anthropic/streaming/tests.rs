use super::super::completion::{CLAUDE_OPUS_4_8, CLAUDE_OPUS_5_5, CLAUDE_SONNET_4_6};
use super::*;
use crate::completion::{
    CompletionRequest, CompletionResponse, Message as RigMessage, request::Document as RigDocument,
};
use crate::driver::{Decoded, decode_events};
use crate::message::{
    AssistantContent, DocumentRange, Opaque, Reasoning, Source, SourceLocation, StopReason,
};
use crate::providers::anthropic::wire::{AnthropicConfig, Quirks};
use crate::wire::{Body, Mode, Operation, Wire};
use serde_json::json;

mod envelope_regressions;
#[cfg(not(target_family = "wasm"))]
mod held_open;

fn wire(model: &str) -> crate::providers::anthropic::Messages {
    AnthropicConfig::new("test-key").completion(model)
}

fn adapter() -> MessagesDecoder {
    MessagesDecoder::new(Quirks::anthropic())
}

fn decode(events: impl IntoIterator<Item = MessagesEvent>) -> Decoded<Completion> {
    decode_events!(adapter(), "anthropic", events)
}

fn classified(frame: &str) -> MessagesEvent {
    let crate::wire::WireEvent::Known(event) = adapter().classify(WireFrame::Text(frame.into()))
    else {
        panic!("{frame} must classify Known");
    };
    event
}

fn text_frames(frames: &[Value]) -> impl Iterator<Item = WireFrame> + '_ {
    frames.iter().map(|f| WireFrame::Text(f.to_string()))
}

pub(super) fn block_start(index: usize, content_block: Value) -> Value {
    json!({"type": "content_block_start", "index": index, "content_block": content_block})
}

pub(super) fn block_delta(index: usize, delta: Value) -> Value {
    json!({"type": "content_block_delta", "index": index, "delta": delta})
}

pub(super) fn block_stop(index: usize) -> Value {
    json!({"type": "content_block_stop", "index": index})
}

pub(super) fn message_start(model: &str, usage: Value) -> Value {
    json!({"type": "message_start", "message": {
        "id": "msg_1", "type": "message", "role": "assistant", "model": model,
        "content": [], "stop_reason": null, "stop_sequence": null, "usage": usage
    }})
}

pub(super) fn message_delta(stop_reason: Option<&str>, usage: Option<Value>) -> Value {
    let mut event = json!({"type": "message_delta", "delta": {"stop_reason": stop_reason}});
    if let Some(usage) = usage {
        event["usage"] = usage;
    }
    event
}

pub(super) fn text_block(text: &str) -> Value {
    json!({"type": "text", "text": text})
}

pub(super) fn tool_block(id: &str, name: &str, input: Value) -> Value {
    json!({"type": "tool_use", "id": id, "name": name, "input": input})
}

pub(super) fn text_delta(text: &str) -> Value {
    json!({"type": "text_delta", "text": text})
}

pub(super) fn json_delta(partial_json: &str) -> Value {
    json!({"type": "input_json_delta", "partial_json": partial_json})
}

fn whole_msg(model: &str, stop_reason: &str, content: Value, usage: Value) -> Value {
    json!({
        "type": "message", "id": "msg_1", "role": "assistant", "model": model,
        "content": content, "stop_reason": stop_reason, "stop_sequence": null, "usage": usage
    })
}

fn decode_on(
    wire: &crate::providers::anthropic::Messages,
    mode: Mode,
    frames: &[Value],
    raw: Value,
) -> Result<CompletionResponse, ProviderError> {
    crate::test_utils::decode_reply(
        wire,
        &CompletionRequest::new("hello"),
        mode,
        text_frames(frames),
        raw,
    )
}

pub(super) fn streamed(frames: &[Value]) -> Result<CompletionResponse, ProviderError> {
    decode_on(
        &wire(CLAUDE_SONNET_4_6),
        Mode::Streaming,
        frames,
        Value::Null,
    )
}

fn whole(message: Value) -> Result<CompletionResponse, ProviderError> {
    decode_on(
        &wire(CLAUDE_SONNET_4_6),
        Mode::Unary,
        &[message],
        Value::Null,
    )
}

pub(super) fn block(index: usize, start: Value, deltas: &[Value]) -> Vec<Value> {
    std::iter::once(block_start(index, start))
        .chain(deltas.iter().map(|d| block_delta(index, d.clone())))
        .chain([block_stop(index)])
        .collect()
}

pub(super) fn reply(blocks: Vec<Vec<Value>>, stop_reason: &str) -> Vec<Value> {
    std::iter::once(message_start(
        CLAUDE_SONNET_4_6,
        json!({"input_tokens": 3, "output_tokens": 1}),
    ))
    .chain(blocks.into_iter().flatten())
    .chain([json!({"type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": null},
            "usage": {"output_tokens": 5}})])
    .collect()
}

pub(super) fn item(content: &AssistantContent) -> Option<&Value> {
    match content {
        AssistantContent::Opaque(Opaque { item, .. }) => Some(item),
        content => content.native_item(),
    }
}

fn built_streaming_body(
    model: &str,
    request: CompletionRequest,
    strict_tools: bool,
) -> Result<Value, ProviderError> {
    let w = wire(model);
    let w = if strict_tools {
        w.with_strict_tools()
    } else {
        w
    };
    let request = <Completion as Operation>::prepare(request, &w.describe())?;
    let encoded = w.encode(request, Mode::Streaming)?;
    match encoded.request.body() {
        Body::Bytes(bytes) => Ok(serde_json::from_slice(bytes)?),
        Body::Multipart(_) => Err(ProviderError::request("the Messages endpoint takes JSON")),
    }
}

#[test]
fn streaming_request_body_invariants() {
    // Marks final combined tool with prompt caching.
    let req = CompletionRequest::new(RigMessage::user("Hi"))
        .max_tokens(64)
        .tools(vec![crate::completion::ToolDefinition::new(
            crate::message::ToolName::new("rig_tool").expect("name"),
            "Rig tool",
            json!({"type": "object", "properties": {}}),
        )])
        .additional_params(json!({"tools": [{"name": "provider_tool", "description": "Provider tool", "input_schema": {"type": "object"}}]}));
    let w = wire(CLAUDE_SONNET_4_6).with_prompt_caching();
    let body =
        crate::test_utils::json_body(&w.encode(req, Mode::Streaming).expect("encodes").request);
    let tools = body["tools"].as_array().expect("tools");
    assert_eq!(tools.len(), 2);
    assert!(tools[0].get("cache_control").is_none());
    assert_eq!(tools[1]["name"], "provider_tool");
    assert_eq!(tools[1]["cache_control"]["type"], "ephemeral");

    // Keeps documents after leading system messages and places mid-conversation system after user turn.
    let doc_req = CompletionRequest::from(vec![
        RigMessage::system("System prompt"),
        RigMessage::assistant("Earlier assistant turn"),
        RigMessage::system("Mid-conversation instruction"),
        RigMessage::user("Prompt"),
    ])
    .max_tokens(64)
    .documents(vec![RigDocument {
        id: "doc1".into(),
        text: "Document text.".into(),
        additional_props: Default::default(),
    }]);
    let body = built_streaming_body(CLAUDE_OPUS_4_8, doc_req, false).expect("builds");
    assert_eq!(body["system"][0]["text"], "System prompt");
    assert_eq!(body["system"].as_array().map(Vec::len), Some(1));
    let msgs = body["messages"].as_array().expect("messages");
    let roles: Vec<_> = msgs
        .iter()
        .map(|m| m["role"].as_str().unwrap_or(""))
        .collect();
    assert_eq!(roles, ["user", "assistant", "user", "system"]);
    assert!(msgs[0].to_string().contains("<file id: doc1>"));
    assert_eq!(
        msgs.iter()
            .filter(|m| m.to_string().contains("<file id: doc1>"))
            .count(),
        1
    );

    // Streaming body equals blocking body + `stream: true`, carrying `output_schema`.
    let schema: schemars::Schema = serde_json::from_value(json!({"title": "WeatherResponse", "type": "object", "properties": {"city": {"type": "string"}}})).expect("schema");
    let schema_req = CompletionRequest::from(vec![
        RigMessage::system("You are helpful"),
        RigMessage::user("What's the weather?"),
    ])
    .temperature(0.5)
    .max_tokens(64)
    .output_schema(schema);
    let sbody = built_streaming_body(CLAUDE_OPUS_4_8, schema_req.clone(), false).expect("builds");
    assert_eq!(sbody["stream"], Value::Bool(true));
    assert_eq!(sbody["output_config"]["format"]["type"], "json_schema");
    assert!(sbody["output_config"]["format"]["schema"].is_object());
    let mut expected = crate::test_utils::json_body(
        &wire(CLAUDE_OPUS_4_8)
            .encode(schema_req, Mode::Unary)
            .expect("encodes")
            .request,
    );
    expected["stream"] = Value::Bool(true);
    assert_eq!(sbody, expected);

    // Drops `tool_choice` when no tools are advertised.
    let no_tools = CompletionRequest::new(RigMessage::user("Hi"))
        .max_tokens(64)
        .tool_choice(crate::message::ToolChoice::Auto);
    let body = built_streaming_body(CLAUDE_OPUS_4_8, no_tools, false).expect("builds");
    assert!(body.get("tool_choice").is_none(), "{body}");
}

#[test]
fn streamed_blocks_assemble_thinking_redacted_calls_and_citations() {
    // Thinking + concatenated signature.
    let frames = reply(
        vec![block(
            0,
            json!({"type": "thinking", "thinking": "", "signature": "open-"}),
            &[
                json!({"type": "thinking_delta", "thinking": "Let me "}),
                json!({"type": "thinking_delta", "thinking": "think."}),
                json!({"type": "signature_delta", "signature": "sig_"}),
                json!({"type": "signature_delta", "signature": "end"}),
            ],
        )],
        "end_turn",
    );
    let r = streamed(&frames).expect("folds");
    let [AssistantContent::Reasoning(reasoning)] = r.choice.as_slice() else {
        panic!("{:?}", r.choice);
    };
    assert_eq!(reasoning.text, "Let me think.");
    assert!(!reasoning.redacted);
    assert_eq!(
        item(&r.choice[0]),
        Some(
            &json!({"type": "thinking", "thinking": "Let me think.", "signature": "open-sig_end"})
        )
    );

    // Redacted thinking.
    let frames = reply(
        vec![block(
            0,
            json!({"type": "redacted_thinking", "data": "redacted_blob"}),
            &[],
        )],
        "end_turn",
    );
    let r = streamed(&frames).expect("folds");
    let [AssistantContent::Reasoning(Reasoning { text, redacted, .. })] = r.choice.as_slice()
    else {
        panic!("{:?}", r.choice);
    };
    assert!(text.is_empty() && *redacted);
    assert_eq!(
        item(&r.choice[0]),
        Some(&json!({"type": "redacted_thinking", "data": "redacted_blob"}))
    );

    // Tool call with caller + fragmented input.
    let frames = reply(
        vec![block(
            0,
            json!({"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}, "caller": {"type": "direct"}}),
            &[json_delta("{\"location\":"), json_delta("\"Paris\"}")],
        )],
        "tool_use",
    );
    let r = streamed(&frames).expect("folds");
    let [AssistantContent::ToolCall(call)] = r.choice.as_slice() else {
        panic!("{:?}", r.choice);
    };
    assert_eq!(call.id.to_string(), "toolu_1");
    assert_eq!(
        call.function.arguments_value(),
        json!({"location": "Paris"})
    );
    assert_eq!(
        item(&r.choice[0]),
        Some(
            &json!({"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"location": "Paris"}, "caller": {"type": "direct"}})
        )
    );
    assert_eq!(r.stop(), StopReason::ToolUse);

    // Citation deltas onto null or [] citations.
    let citation = json!({"type": "char_location", "cited_text": "The grass is green.", "document_index": 0, "document_title": "Example", "start_char_index": 0, "end_char_index": 20});
    for opening in [json!(null), json!([])] {
        let frames = reply(
            vec![block(
                0,
                json!({"type": "text", "text": "", "citations": opening}),
                &[
                    json!({"type": "citations_delta", "citation": citation}),
                    text_delta("the grass is green"),
                ],
            )],
            "end_turn",
        );
        let r = streamed(&frames).expect("folds");
        let [AssistantContent::Text(t)] = r.choice.as_slice() else {
            panic!("{:?}", r.choice);
        };
        assert_eq!(t.text, "the grass is green");
        assert_eq!(
            r.choice[0].native_item().and_then(|i| i.get("citations")),
            Some(&json!([citation]))
        );
    }

    // Leading fallback is kept (non-replay); late fallback fails.
    let fallback = json!({"type": "fallback", "model": "claude-opus-4-8"});
    let leading = streamed(&reply(
        vec![
            block(0, fallback.clone(), &[]),
            block(1, text_block(""), &[text_delta("hi")]),
        ],
        "end_turn",
    ))
    .expect("leading fallback");
    assert!(matches!(
        leading.choice.first(),
        Some(AssistantContent::Opaque(Opaque { replay: false, .. }))
    ));
    assert!(
        streamed(&reply(
            vec![
                block(0, text_block(""), &[text_delta("hi")]),
                block(1, fallback, &[])
            ],
            "end_turn"
        ))
        .is_err()
    );
}

#[test]
fn malformed_streams_and_classifications() {
    // Missing stop_reason is truncated.
    let mut frames = reply(vec![block(0, text_block("partial"), &[])], "end_turn");
    if let Some(d) = frames.last_mut() {
        d["delta"]["stop_reason"] = Value::Null;
    }
    frames.push(json!({"type": "message_stop"}));
    assert!(matches!(streamed(&frames), Err(ProviderError::Truncated)));

    // Bad deltas fail the reply.
    for delta in [
        json_delta("{}"),
        json!({"text": "hello"}),
        json!({"type": "text_delta", "text": 42}),
    ] {
        assert!(
            streamed(&reply(
                vec![block(0, text_block(""), std::slice::from_ref(&delta))],
                "end_turn"
            ))
            .is_err(),
            "{delta}"
        );
    }

    // Whole reply block without string `type` fails.
    let bad_whole = whole_msg(
        CLAUDE_SONNET_4_6,
        "end_turn",
        json!([{"text": "hi"}]),
        json!({"input_tokens": 3, "output_tokens": 1}),
    );
    let decoded = decode_on(
        &wire(CLAUDE_SONNET_4_6),
        Mode::Unary,
        std::slice::from_ref(&bad_whole),
        bad_whole.clone(),
    );
    assert!(
        matches!(&decoded, Err(ProviderError::Response(m)) if m.contains("block 0 has no string `type`")),
        "{decoded:?}"
    );

    // Classifier dispatch: unknown vs known ping vs corrupt.
    let a = adapter();
    assert!(
        matches!(a.classify(WireFrame::Text(r#"{"type":"something_new_from_anthropic","field":"x"}"#.into())), crate::wire::WireEvent::Unknown { event_type, .. } if event_type == "something_new_from_anthropic")
    );
    assert!(
        matches!(a.classify(WireFrame::Text(r#"{"type":"ping"}"#.into())), crate::wire::WireEvent::Known(ev) if ev.kind() == "ping")
    );
    assert!(matches!(
        a.classify(WireFrame::Text("{not json".into())),
        crate::wire::WireEvent::Corrupt(_)
    ));

    // Null message in message_start is a Known no-op.
    assert!(
        decode([classified(r#"{"type":"message_start","message":null}"#)])
            .events()
            .is_empty()
    );
}

#[test]
fn cache_usage_from_message_start_survives_output_only_terminal_delta() {
    let frames = [
        message_start(
            CLAUDE_SONNET_4_6,
            json!({"input_tokens": 10, "output_tokens": 0, "cache_creation_input_tokens": 4, "cache_read_input_tokens": 6, "cache_creation": {"ephemeral_1h_input_tokens": 3, "ephemeral_5m_input_tokens": 1}}),
        ),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": null}, "usage": {"output_tokens": 3}}),
    ];
    let decoded = crate::driver::feed_frames!(
        adapter(),
        document::Message::default,
        "anthropic",
        text_frames(&frames)
    );
    let response = decoded.outcome.expect("ends");
    assert_eq!(response.usage.input_tokens, Some(20));
    assert_eq!(response.usage.cache_creation_input_tokens, Some(4));
    assert_eq!(response.usage.cached_input_tokens, Some(6));
    assert_eq!(response.usage.output_tokens, Some(3));
    assert_eq!(response.usage.total_tokens, Some(23));
    let usage = &response.raw["usage"];
    assert_eq!(usage["cache_creation_input_tokens"], 4);
    assert_eq!(usage["cache_read_input_tokens"], 6);
    assert_eq!(usage["cache_creation"]["ephemeral_1h_input_tokens"], 3);
}

#[cfg(not(target_family = "wasm"))]
mod terminal_emission {
    use super::wire;
    use crate::completion::{CompletionRequest, CompletionResponse};
    use crate::error::ProviderError;
    use crate::streaming::{Item, StreamEvent};
    use crate::test_utils::MockStreamingClient;
    use futures::StreamExt;

    const MESSAGE_START: &str = r#"{"type":"message_start","message":{"id":"msg_1","role":"assistant","content":[],"model":"claude-sonnet-4-6","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":5,"output_tokens":0}}}"#;
    const TEXT_START: &str =
        r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#;
    const TEXT_DELTA: &str =
        r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}"#;
    const MESSAGE_DELTA: &str = r#"{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":3}}"#;
    const OVERLOADED: &str =
        r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#;

    fn sse(frames: &[&str]) -> bytes::Bytes {
        bytes::Bytes::from(
            frames
                .iter()
                .map(|f| format!("data: {f}\n\n"))
                .collect::<String>(),
        )
    }

    async fn drain(
        mut stream: crate::streaming::Streamed<crate::operation::Completion>,
    ) -> (Vec<String>, bool, Result<CompletionResponse, ProviderError>) {
        let (mut texts, mut saw_error) = (Vec::new(), false);
        while let Some(item) = stream.next().await {
            match item {
                Ok(Item::Event(StreamEvent::Text { text, .. })) => texts.push(text),
                Ok(_) => {}
                Err(_) => saw_error = true,
            }
        }
        (texts, saw_error, stream.finish().await)
    }

    #[tokio::test]
    async fn errored_stream_forwards_the_error_and_no_end() {
        let bound = crate::driver::Model::new(
            wire(super::CLAUDE_SONNET_4_6),
            crate::test_utils::SequencedStreamingHttpClient::new(vec![
                Ok(sse(&[MESSAGE_START, TEXT_START, TEXT_DELTA])),
                Err(crate::http_client::Error::non_success_with_details(
                    http::StatusCode::BAD_GATEWAY,
                    http::HeaderMap::new(),
                    "connection reset".to_string(),
                )),
            ]),
        );
        let (texts, saw_error, finished) = drain(
            bound
                .stream(CompletionRequest::new("hello"))
                .expect("opens"),
        )
        .await;
        assert_eq!(texts, ["hi"]);
        assert!(saw_error && finished.is_err());
    }

    #[tokio::test]
    async fn input_tokens_prefer_the_terminal_delta_and_fall_back_to_message_start() {
        let start = |n: usize| {
            super::message_start(
                super::CLAUDE_SONNET_4_6,
                serde_json::json!({"input_tokens": n, "output_tokens": 0}),
            )
            .to_string()
        };
        let delta = |n: usize| {
            format!(
                r#"{{"type":"message_delta","delta":{{"stop_reason":"end_turn","stop_sequence":null}},"usage":{{"input_tokens":{n},"output_tokens":3}}}}"#
            )
        };
        for (s, d, expected) in [
            (start(0), delta(9), 9),
            (start(5), MESSAGE_DELTA.to_owned(), 5),
            (start(5), delta(5), 5),
            (start(5), delta(0), 5),
        ] {
            let bound = crate::driver::Model::new(
                wire(super::CLAUDE_SONNET_4_6),
                MockStreamingClient {
                    sse_bytes: sse(&[&s, TEXT_START, TEXT_DELTA, &d]),
                },
            );
            let (_, _, finished) = drain(
                bound
                    .stream(CompletionRequest::new("hello"))
                    .expect("opens"),
            )
            .await;
            assert_eq!(
                finished.expect("completes").usage.input_tokens,
                Some(expected)
            );
        }

        // Zeroed terminal input keeps start count via driver::tests::reply_usage too.
        let usage = crate::driver::tests::reply_usage(
            wire(super::CLAUDE_SONNET_4_6),
            MockStreamingClient {
                sse_bytes: sse(&[
                    MESSAGE_START,
                    TEXT_START,
                    TEXT_DELTA,
                    &delta(0),
                    r#"{"type":"message_stop"}"#,
                ]),
            },
            crate::wire::Mode::Streaming,
        )
        .await;
        assert_eq!(usage.input_tokens, Some(5));
    }

    #[tokio::test]
    async fn an_in_band_overloaded_event_is_retryable_like_its_http_rejection() -> anyhow::Result<()>
    {
        let mut headers = http::HeaderMap::new();
        headers.insert(
            http::header::CONTENT_TYPE,
            http::HeaderValue::from_static("text/event-stream"),
        );
        headers.insert("request-id", http::HeaderValue::from_static("req_stream"));
        let bound = crate::driver::Model::new(
            wire(super::CLAUDE_SONNET_4_6),
            crate::test_utils::NonSuccessStreamingClient {
                status: http::StatusCode::OK,
                headers,
                body: sse(&[MESSAGE_START, TEXT_START, TEXT_DELTA, OVERLOADED]),
            },
        );
        let mut stream = bound.stream(CompletionRequest::new("hello"))?;
        let mut error = None;
        while let Some(item) = stream.next().await {
            if let Err(err) = item {
                error = Some(err);
                break;
            }
        }
        let error = error.ok_or_else(|| anyhow::anyhow!("the stream yielded no error"))?;
        let rejected =
            ProviderError::from_http_response(http::StatusCode::SERVICE_UNAVAILABLE, OVERLOADED);
        anyhow::ensure!(rejected.is_retryable() && error.is_retryable(), "{error:?}");
        let report = error.report();
        anyhow::ensure!(
            report.retryable && report.code.as_deref() == Some("overloaded_error"),
            "{report:?}"
        );
        Ok(())
    }
}

#[test]
fn every_messages_event_has_a_sample() {
    let samples: Vec<MessagesEvent> = [
        r#"{"type":"message_start","message":null}"#,
        r#"{"type":"message","id":"msg_1","role":"assistant","model":"m","content":[],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":1,"output_tokens":1}}"#,
        r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#,
        r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"x"}}"#,
        r#"{"type":"content_block_stop","index":0}"#,
        r#"{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":1}}"#,
        r#"{"type":"message_stop"}"#,
        r#"{"type":"ping"}"#,
        r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#,
    ]
    .into_iter()
    .map(classified)
    .collect();
    let index = |event: &MessagesEvent| {
        KNOWN_EVENT_TYPES
            .iter()
            .position(|k| *k == event.kind())
            .unwrap_or(usize::MAX)
    };
    crate::test_utils::history::assert_every_variant(&samples, index, KNOWN_EVENT_TYPES.len());
}

#[test]
fn an_invented_item_and_field_survive_decode_and_same_model_replay() {
    let invented = json!({"type": "frobnicate", "payload": {"x": 1}});
    let text = json!({"type": "text", "text": "hi", "sparkle": true});
    let w = wire(CLAUDE_SONNET_4_6);
    let whole_body = whole_msg(
        CLAUDE_SONNET_4_6,
        "end_turn",
        json!([invented, text]),
        json!({"input_tokens": 3, "output_tokens": 1}),
    );
    let unary = decode_on(
        &w,
        Mode::Unary,
        std::slice::from_ref(&whole_body),
        whole_body.clone(),
    )
    .expect("folds");
    let stream = streamed(&reply(
        vec![
            block(0, invented.clone(), &[]),
            block(
                1,
                json!({"type": "text", "text": "", "sparkle": true}),
                &[text_delta("hi")],
            ),
        ],
        "end_turn",
    ))
    .expect("folds");
    assert_eq!(unary.message(), stream.message());

    for response in [unary, stream] {
        let req = CompletionRequest::from(vec![
            RigMessage::user("hello"),
            response.message().expect("turn"),
            RigMessage::user("again"),
        ]);
        let req = Completion::prepare(req, &w.describe()).expect("adapts");
        let body =
            crate::test_utils::json_body(&w.encode(req, Mode::Unary).expect("encodes").request);
        assert_eq!(body["messages"][1]["content"], json!([invented, text]));
    }
}

#[test]
fn an_empty_reply_folds_the_same_whole_or_streamed() {
    for reason in [
        "end_turn",
        "stop_sequence",
        "max_tokens",
        "model_context_window_exceeded",
        "tool_use",
        "pause_turn",
        "refusal",
        "sensitive",
    ] {
        let s = streamed(&reply(vec![], reason)).map(|r| r.stop());
        let w = whole(whole_msg(
            CLAUDE_SONNET_4_6,
            reason,
            json!([]),
            json!({"input_tokens": 3, "output_tokens": 5}),
        ))
        .map(|r| r.stop());
        assert!(s.is_ok(), "{reason}: {s:?}");
        assert_eq!(w.as_ref().ok(), s.as_ref().ok(), "{reason}: {w:?}");
    }
}

#[test]
fn a_stop_reason_states_every_open_block_complete() {
    let without_stops = |reason: &str, input: &str| {
        let mut frames = reply(Vec::new(), reason);
        let end = frames.pop().expect("the message_delta");
        frames.extend([
            block_start(
                0,
                json!({"type": "thinking", "thinking": "", "signature": ""}),
            ),
            block_delta(0, json!({"type": "thinking_delta", "thinking": "plan"})),
            block_delta(0, json!({"type": "signature_delta", "signature": "sig"})),
            block_start(1, tool_block("toolu_a", "f", json!({}))),
            block_delta(1, json_delta(input)),
            end,
        ]);
        frames
    };
    let response = streamed(&without_stops("tool_use", "{\"x\":1}")).expect("folds");
    assert_eq!(response.stop(), StopReason::ToolUse);
    assert_eq!(
        item(&response.choice[0]),
        Some(&json!({"type": "thinking", "thinking": "plan", "signature": "sig"}))
    );
    assert_eq!(
        item(&response.choice[1]),
        Some(&tool_block("toolu_a", "f", json!({"x": 1})))
    );

    let cut = streamed(&without_stops("max_tokens", "{\"x\":")).expect("folds");
    assert_eq!(cut.stop(), StopReason::Length);
    assert!(item(&cut.choice[0]).is_some() && item(&cut.choice[1]).is_none());
    assert!(
        streamed(&without_stops("tool_use", "{\"x\":"))
            .expect("folds")
            .stop()
            .is_failure()
    );
}

#[test]
fn open_calls_and_implicit_block_starts() {
    for input in [None, Some("{\"x\":1}")] {
        let mut frames = reply(Vec::new(), "max_tokens");
        let end = frames.pop().expect("the message_delta");
        frames.push(block_start(0, tool_block("toolu_a", "f", json!({}))));
        frames.extend(input.map(|i| block_delta(0, json_delta(i))));
        frames.push(end);
        let cut = streamed(&frames).expect("folds");
        let unfinished: Vec<String> = cut.unfinished_calls().map(|c| c.id.to_string()).collect();
        assert_eq!(unfinished, ["toolu_a"], "{input:?}: {:?}", cut.choice);
    }

    let frames = reply(
        vec![vec![block_delta(0, text_delta("hi")), block_stop(0)]],
        "end_turn",
    );
    let response = streamed(&frames).expect("decodes");
    assert!(matches!(response.choice.as_slice(), [AssistantContent::Text(t)] if t.text == "hi"));
}

const PROGRESS_UPDATE_TEXT: &str = "Confirmed the retry path never refreshes the expired token. Editing auth.py to add the refresh call.";

#[test]
fn progress_update_blocks_survive_decoding_and_replay_under_every_display() {
    let w = wire(CLAUDE_OPUS_5_5);
    let thinking = |idx, text: &str, sig: &str| {
        block(
            idx,
            json!({"type": "thinking", "thinking": "", "signature": ""}),
            &[
                json!({"type": "thinking_delta", "thinking": text}),
                json!({"type": "signature_delta", "signature": sig}),
            ],
        )
    };
    for update_text in ["", PROGRESS_UPDATE_TEXT] {
        let expected_content = json!([
            {"type": "thinking", "thinking": "", "signature": "EqMBCkYICxIM-reasoning"},
            {"type": "thinking", "thinking": update_text, "signature": "Es8CCkYICxIM-update"},
            {"type": "tool_use", "id": "toolu_01D7FLrfh4GYq7yT1ULFeyMV", "name": "edit_file", "input": {"path": "auth.py", "content": "..."}}
        ]);
        let unary_frames = vec![whole_msg(
            CLAUDE_OPUS_5_5,
            "tool_use",
            expected_content.clone(),
            json!({"input_tokens": 120, "output_tokens": 80}),
        )];
        let mut stream_frames = vec![message_start(
            CLAUDE_OPUS_5_5,
            json!({"input_tokens": 120, "output_tokens": 1}),
        )];
        stream_frames.extend(thinking(0, "", "EqMBCkYICxIM-reasoning"));
        stream_frames.extend(thinking(1, update_text, "Es8CCkYICxIM-update"));
        stream_frames.extend(block(
            2,
            tool_block("toolu_01D7FLrfh4GYq7yT1ULFeyMV", "edit_file", json!({})),
            &[json_delta("{\"path\": \"auth.py\", \"content\": \"...\"}")],
        ));
        stream_frames.extend([json!({"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": null}, "usage": {"output_tokens": 80}}), json!({"type": "message_stop"})]);

        for (mode, frames) in [
            (Mode::Unary, &unary_frames),
            (Mode::Streaming, &stream_frames),
        ] {
            let response = decode_on(&w, mode, frames, Value::Null).expect("folds");
            let items: Vec<Value> = response.choice.iter().filter_map(item).cloned().collect();
            assert_eq!(Value::Array(items), expected_content, "{mode:?}");
            let mut req = CompletionRequest::from(vec![
                RigMessage::user("The login test fails after an hour of uptime."),
                response.message().expect("turn"),
                RigMessage::tool_result(
                    crate::message::CallId::from_wire("toolu_01D7FLrfh4GYq7yT1ULFeyMV"),
                    crate::message::ToolName::new("edit_file").expect("name"),
                    "saved",
                ),
            ])
            .tool(crate::completion::ToolDefinition::new(
                crate::message::ToolName::new("edit_file").expect("name"),
                "Edit a file.",
                json!({"type": "object", "properties": {}}),
            ));
            req = Completion::prepare(req, &w.describe()).expect("adapts");
            let body =
                crate::test_utils::json_body(&w.encode(req, Mode::Unary).expect("encodes").request);
            assert_eq!(body["messages"][1]["content"], expected_content, "{mode:?}");
        }
    }
}

fn citations_of(
    response: &CompletionResponse,
) -> Vec<(String, Vec<(Option<std::ops::Range<usize>>, Vec<Source>)>)> {
    response
        .choice
        .iter()
        .filter_map(|c| match c {
            AssistantContent::Text(t) => Some((
                t.text.clone(),
                t.citations()
                    .iter()
                    .map(|c| (c.span.map(|s| s.range()), c.sources.clone()))
                    .collect(),
            )),
            _ => None,
        })
        .collect()
}

#[test]
fn every_citation_kind_resolves_the_same_unary_and_streamed() {
    use crate::providers::anthropic::wire::{ANTHROPIC, MINIMAX, MOONSHOT, XIAOMIMIMO, ZAI};

    let doc_loc = |index, within| SourceLocation::Document {
        index: Some(index),
        id: None,
        within: Some(within),
    };
    let cases = [
        (
            "The grass is green.",
            json!({"type": "char_location", "cited_text": "The grass is green.", "document_index": 0, "document_title": "Lawn", "start_char_index": 0, "end_char_index": 20, "file_id": "file_1"}),
            vec![
                Source::new(SourceLocation::Document {
                    index: Some(0),
                    id: Some("file_1".into()),
                    within: Some(DocumentRange::Chars(0..20)),
                })
                .title("Lawn")
                .cited_text("The grass is green."),
            ],
        ),
        (
            "Pages two and three.",
            json!({"type": "page_location", "cited_text": "Two. Three.", "document_index": 1, "document_title": null, "start_page_number": 2, "end_page_number": 4}),
            vec![Source::new(doc_loc(1, DocumentRange::Pages(2..4))).cited_text("Two. Three.")],
        ),
        (
            "Block one.",
            json!({"type": "content_block_location", "cited_text": "One.", "document_index": 2, "document_title": "Blocks", "start_block_index": 1, "end_block_index": 2}),
            vec![
                Source::new(doc_loc(2, DocumentRange::Blocks(1..2)))
                    .title("Blocks")
                    .cited_text("One."),
            ],
        ),
        (
            "Café opens at nine.",
            json!({"type": "search_result_location", "cited_text": "Opens 9am.", "source": "https://example.com/cafe", "title": "Café", "search_result_index": 3, "start_block_index": 0, "end_block_index": 1}),
            vec![
                Source::new(SourceLocation::SearchResult {
                    index: 3,
                    source: "https://example.com/cafe".into(),
                    blocks: Some(0..1),
                })
                .title("Café")
                .cited_text("Opens 9am."),
            ],
        ),
        (
            "Rust 2.0 shipped.",
            json!({"type": "web_search_result_location", "cited_text": "Rust 2.0 is out.", "url": "https://example.com/rust", "title": "Rust", "encrypted_index": "Eo8B"}),
            vec![
                Source::new(SourceLocation::Url {
                    url: "https://example.com/rust".into(),
                })
                .title("Rust")
                .cited_text("Rust 2.0 is out."),
            ],
        ),
        (
            "Unknown.",
            json!({"type": "frobnicate_location", "cited_text": "?"}),
            vec![],
        ),
    ];
    let expected: Vec<_> = cases
        .iter()
        .map(|(text, _, sources)| {
            (
                (*text).to_owned(),
                (!sources.is_empty())
                    .then(|| (None, sources.clone()))
                    .into_iter()
                    .collect(),
            )
        })
        .collect();
    let frames = reply(
        cases
            .iter()
            .enumerate()
            .map(|(i, (text, citation, _))| {
                block(
                    i,
                    json!({"type": "text", "text": "", "citations": null}),
                    &[
                        json!({"type": "citations_delta", "citation": citation}),
                        text_delta(text),
                    ],
                )
            })
            .collect(),
        "end_turn",
    );
    for (dialect, model) in [
        (&ANTHROPIC, CLAUDE_SONNET_4_6),
        (&ZAI, "glm-5"),
        (&MINIMAX, "MiniMax-M2.7"),
        (&MOONSHOT, "kimi-k3"),
        (&XIAOMIMIMO, "mimo-v2.5"),
    ] {
        let content: Vec<Value> = cases.iter().map(|(text, citation, _)| json!({"type": "text", "text": text, "citations": [citation]})).collect();
        let whole_body = whole_msg(
            model,
            "end_turn",
            Value::Array(content),
            json!({"input_tokens": 3, "output_tokens": 1}),
        );
        let w = AnthropicConfig::with_key(dialect, "test-key").completion(model);
        let unary = decode_on(
            &w,
            Mode::Unary,
            std::slice::from_ref(&whole_body),
            whole_body.clone(),
        )
        .expect("folds");
        let stream = decode_on(&w, Mode::Streaming, &frames, whole_body).expect("folds");
        for response in [&unary, &stream] {
            assert_eq!(citations_of(response), expected, "{}", dialect.name);
            for (content, (_, citation, _)) in response.choice.iter().zip(&cases) {
                assert_eq!(
                    content.native_item().and_then(|i| i.get("citations")),
                    Some(&json!([citation])),
                    "{}",
                    dialect.name
                );
            }
        }
    }

    // Citations missing a source stay native; citations without passage/title still cite source.
    for citation in [
        json!({"type": "web_search_result_location", "cited_text": "x"}),
        json!({"type": "search_result_location", "cited_text": "x", "search_result_index": 0}),
        json!("not an object"),
    ] {
        let r = streamed(&reply(
            vec![block(
                0,
                text_block("Claim."),
                &[json!({"type": "citations_delta", "citation": citation})],
            )],
            "end_turn",
        ))
        .expect("folds");
        let [AssistantContent::Text(t)] = r.choice.as_slice() else {
            panic!("{:?}", r.choice);
        };
        assert!(t.citations().is_empty(), "{citation}");
        assert_eq!(
            r.choice[0].native_item().and_then(|i| i.get("citations")),
            Some(&json!([citation]))
        );
    }

    let url_cite = json!({"type": "web_search_result_location", "url": "https://example.com/rust"});
    let expected_url = vec![(
        "Rust 2.0 shipped.".to_owned(),
        vec![(
            None,
            vec![Source::new(SourceLocation::Url {
                url: "https://example.com/rust".into(),
            })],
        )],
    )];
    for frames in [
        reply(
            vec![block(
                0,
                json!({"type": "text", "text": "", "citations": [url_cite]}),
                &[text_delta("Rust 2.0 shipped.")],
            )],
            "end_turn",
        ),
        reply(
            vec![block(
                0,
                text_block(""),
                &[
                    json!({"type": "citations_delta", "citation": url_cite}),
                    text_delta("Rust 2.0 shipped."),
                ],
            )],
            "end_turn",
        ),
    ] {
        assert_eq!(
            citations_of(&streamed(&frames).expect("folds")),
            expected_url
        );
    }
}

fn cost_with(
    quirks: Quirks,
    requested: &str,
    facts: Option<crate::catalog::ModelFacts>,
    frames: &[Value],
) -> Option<crate::completion::Cost> {
    let origin = crate::message::Origin::new(
        crate::providers::anthropic::wire::MESSAGES_API,
        "anthropic",
        requested,
    );
    let mut fold = crate::operation::ReplyFold::new(origin);
    if let Some(facts) = facts {
        fold = fold.with_facts(facts);
    }
    let decoded = crate::driver::Reply::new(
        fold,
        crate::wire::Reader::new(MessagesDecoder::new(quirks), document::Message::default),
    )
    .decode(text_frames(frames), "anthropic", Value::Null);
    decoded.outcome.expect("the reply ends").usage.cost
}

fn cost_of(quirks: Quirks, requested: &str, frames: &[Value]) -> Option<crate::completion::Cost> {
    cost_with(quirks, requested, None, frames)
}

fn written(written: u64, split: Value) -> Value {
    json!({"input_tokens": 4, "output_tokens": 8, "cache_read_input_tokens": 0, "cache_creation_input_tokens": written, "cache_creation": split})
}

fn priced(quirks: Quirks, usage: Value) -> Option<crate::completion::Cost> {
    cost_of(
        quirks,
        CLAUDE_OPUS_5_5,
        &[whole_msg(CLAUDE_OPUS_5_5, "end_turn", json!([]), usage)],
    )
}

#[test]
fn anthropic_cache_lifetime_and_split_pricing() {
    // Each cache lifetime has its price.
    for (short, long, expected) in [
        (22_002, 0, 0.110186),
        (0, 22_002, 0.176192),
        (11_001, 11_001, 0.143189),
        (0, 0, 0.000176),
    ] {
        let split = json!({"ephemeral_5m_input_tokens": short, "ephemeral_1h_input_tokens": long});
        let cost = priced(Quirks::anthropic(), written(short + long, split)).expect("priced");
        assert!(
            cost.is_complete() && (cost.total - expected).abs() < 1e-9,
            "{short}/{long}: {cost:?}"
        );
    }

    // Without a requested model, uses the model named in the reply.
    let split_1h = json!({"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 22_002});
    let msg = whole_msg(
        CLAUDE_OPUS_5_5,
        "end_turn",
        json!([]),
        written(22_002, split_1h.clone()),
    );
    let cost = cost_of(Quirks::anthropic(), "", &[msg]).expect("priced");
    assert!((cost.total - 0.176192).abs() < 1e-9, "{cost:?}");

    // Earlier message_delta split is priced.
    let early_split = [
        message_start(
            CLAUDE_OPUS_5_5,
            json!({"input_tokens": 4, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 22_002}),
        ),
        message_delta(None, Some(json!({"cache_creation": split_1h}))),
        message_delta(Some("end_turn"), Some(json!({"output_tokens": 8}))),
    ];
    let cost = cost_of(Quirks::anthropic(), CLAUDE_OPUS_5_5, &early_split).expect("priced");
    assert!(
        cost.is_complete() && (cost.total - 0.176192).abs() < 1e-9,
        "{cost:?}"
    );

    // Malformed terminal split leaves writes unpriced.
    let bad_terminal = [
        message_start(
            CLAUDE_OPUS_5_5,
            written(
                100,
                json!({"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 100}),
            ),
        ),
        message_delta(
            Some("end_turn"),
            Some(json!({"output_tokens": 8, "cache_creation": "invalid"})),
        ),
    ];
    let cost = cost_of(Quirks::anthropic(), CLAUDE_OPUS_5_5, &bad_terminal).expect("known parts");
    assert_eq!(cost.cache_write, None);
    assert!(!cost.is_complete());

    // Missing or contradictory split leaves writes unpriced.
    for split in [
        Value::Null,
        json!({}),
        json!({"ephemeral_5m_input_tokens": 100}),
        json!({"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": "100"}),
        json!({"ephemeral_5m_input_tokens": -1, "ephemeral_1h_input_tokens": 101}),
        json!({"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 99}),
        json!({"ephemeral_5m_input_tokens": u64::MAX, "ephemeral_1h_input_tokens": 101}),
    ] {
        let cost = priced(Quirks::anthropic(), written(100, split.clone())).expect("known parts");
        assert_eq!(cost.cache_write, None, "{split}");
        assert!(
            !cost.is_complete() && (cost.total - 0.000176).abs() < 1e-9,
            "{split}: {cost:?}"
        );
    }

    // Gateways keep the catalog's single write price.
    let split = json!({"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 100});
    let pricing = crate::catalog::Catalog::builtin()
        .get_vendor("anthropic", CLAUDE_OPUS_5_5)
        .and_then(|r| r.spec.pricing.as_ref());
    let usage = crate::completion::Usage::new()
        .input_tokens(104)
        .output_tokens(8)
        .cached_input_tokens(0)
        .cache_creation_input_tokens(100);
    assert_eq!(
        priced(Quirks::gateway(), written(100, split)),
        pricing.and_then(|p| p.cost(&usage))
    );
}

#[test]
fn anthropic_long_context_and_invalid_rate_ttl_pricing() {
    let model = "claude-haiku-5-5";
    let usage = json!({"input_tokens": 50_000, "output_tokens": 10_000, "cache_read_input_tokens": 40_000, "cache_creation_input_tokens": 60_000, "cache_creation": {"ephemeral_5m_input_tokens": 20_000, "ephemeral_1h_input_tokens": 40_000}});
    let frames = [
        message_start(model, usage),
        message_delta(Some("end_turn"), Some(json!({"output_tokens": 10_000}))),
    ];
    let cost = cost_of(Quirks::anthropic(), model, &frames).expect("priced");
    assert!(cost.is_complete(), "{cost:?}");
    let (ei, eo, er, ew) = (
        50_000.0 * 0.5 / 1e6,
        10_000.0 * 2.5 / 1e6,
        40_000.0 * 0.05 / 1e6,
        (20_000.0 * 0.625 + 40_000.0 * 1.0) / 1e6,
    );
    for (got, exp) in [
        (cost.input, ei),
        (cost.output, eo),
        (cost.cache_read, er),
        (cost.cache_write, ew),
    ] {
        assert!((got.unwrap_or(-1.0) - exp).abs() < 1e-12);
    }
    assert!((cost.total - (ei + eo + er + ew)).abs() < 1e-12);

    // Negative cache_write rate and sparse long-context bracket.
    let custom = "claude-custom-ttl";
    let anthropic = crate::providers::registry::ProviderId::catalog("anthropic").expect("known");
    let frames = [
        message_start(
            custom,
            json!({"input_tokens": 50_000, "output_tokens": 10_000, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 60_000, "cache_creation": {"ephemeral_5m_input_tokens": 60_000, "ephemeral_1h_input_tokens": 0}}),
        ),
        message_delta(Some("end_turn"), Some(json!({"output_tokens": 10_000}))),
    ];
    let decode_cost = |spec: crate::catalog::ModelSpec| {
        cost_with(
            Quirks::anthropic(),
            custom,
            Some(crate::catalog::ModelFacts::new(spec)),
            &frames,
        )
    };
    let neg = decode_cost(
        crate::catalog::ModelSpec::new(anthropic, custom)
            .with_pricing(crate::catalog::Pricing::new(1.0, 5.0).with_cache_write(-1.0)),
    )
    .expect("partial");
    assert!(neg.cache_write.is_none() && !neg.is_complete());
    let sparse = crate::catalog::ModelSpec::new(anthropic, custom).with_pricing(
        crate::catalog::Pricing::new(1.0, 5.0).with_long_context(crate::catalog::LongContext::new(
            100_000,
            crate::catalog::Rates {
                input: Some(2.0),
                output: None,
                ..crate::catalog::Rates::default()
            },
        )),
    );
    assert_eq!(decode_cost(sparse), None);
}

#[test]
fn streaming_usage_overflow_running_counts_and_placeholders() {
    // Overflow fails without panic.
    let mut frames = reply(Vec::new(), "end_turn");
    if let Some(start) = frames.first_mut() {
        start["message"]["usage"] =
            json!({"input_tokens": u64::MAX, "cache_read_input_tokens": 1, "output_tokens": 1});
    }
    assert!(streamed(&frames).is_err_and(|e| e.to_string().contains("overflow")));

    // Running output and thinking counts survive empty terminal usage; explicit zero overrides.
    let start = message_start(
        CLAUDE_SONNET_4_6,
        json!({"input_tokens": 10, "output_tokens": 1}),
    );
    let running = message_delta(
        None,
        Some(json!({"output_tokens": 50, "output_tokens_details": {"thinking_tokens": 12}})),
    );
    for terminal in [
        message_delta(Some("end_turn"), None),
        message_delta(Some("end_turn"), Some(json!({}))),
    ] {
        let r = streamed(&[start.clone(), running.clone(), terminal]).expect("decodes");
        assert_eq!(
            (
                r.usage.input_tokens,
                r.usage.output_tokens,
                r.usage.reasoning_tokens,
                r.usage.total_tokens
            ),
            (Some(10), Some(50), Some(12), Some(60))
        );
        assert_eq!(r.raw["usage"]["output_tokens"], 50);
    }
    let zero = message_delta(
        Some("end_turn"),
        Some(json!({"output_tokens": 0, "output_tokens_details": {"thinking_tokens": 0}})),
    );
    let r = streamed(&[start, running, zero]).expect("decodes");
    assert_eq!(
        (
            r.usage.output_tokens,
            r.usage.reasoning_tokens,
            r.usage.total_tokens
        ),
        (Some(0), Some(0), Some(10))
    );

    // Placeholder output/thinking counts in message_start are not promoted.
    let start = message_start(
        CLAUDE_SONNET_4_6,
        json!({"input_tokens": 10, "output_tokens": 1, "output_tokens_details": {"thinking_tokens": 2}}),
    );
    let terminal = message_delta(Some("end_turn"), None);
    let input_only = message_delta(None, Some(json!({"input_tokens": 15})));
    for (frames, expected_input) in [
        (vec![start.clone(), terminal.clone()], 10),
        (vec![start, input_only, terminal], 15),
    ] {
        let r = streamed(&frames).expect("decodes");
        assert_eq!(
            (
                r.usage.input_tokens,
                r.usage.output_tokens,
                r.usage.reasoning_tokens,
                r.usage.total_tokens
            ),
            (Some(expected_input), None, None, None)
        );
    }
}
