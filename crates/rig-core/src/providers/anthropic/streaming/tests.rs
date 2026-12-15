use super::super::completion::{CLAUDE_OPUS_4_8, CLAUDE_OPUS_5_5, CLAUDE_SONNET_4_6};
use super::*;
use crate::completion::CompletionRequest;
use crate::completion::Message as RigMessage;
use crate::completion::request::Document as RigDocument;
use crate::driver::{Decoded, decode_events};
use crate::message::{
    AssistantContent, DocumentRange, Opaque, Reasoning, Source, SourceLocation, StopReason,
};
use crate::providers::anthropic::wire::{AnthropicConfig, Quirks};
use crate::wire::Mode;
use serde_json::json;

mod envelope_regressions;
#[cfg(not(target_family = "wasm"))]
mod held_open;

/// A fresh decoder, for its classifier.
fn adapter() -> MessagesDecoder {
    MessagesDecoder::new(Quirks::anthropic())
}

/// Decode `events` through one decoder as one reply, then EOF.
fn decode(events: impl IntoIterator<Item = MessagesEvent>) -> Decoded<Completion> {
    decode_events!(
        MessagesDecoder::new(Quirks::anthropic()),
        "anthropic",
        events
    )
}

/// The event one wire frame classifies to.
fn classified(frame: &str) -> MessagesEvent {
    let crate::wire::WireEvent::Known(event) = adapter().classify(WireFrame::Text(frame.into()))
    else {
        panic!("{frame} must classify Known");
    };
    event
}

/// The response the stream of `frames` folds into on the Anthropic wire.
fn streamed(frames: &[Value]) -> Result<crate::completion::CompletionResponse, ProviderError> {
    let wire = AnthropicConfig::new("test-key").completion(CLAUDE_SONNET_4_6);
    crate::test_utils::decode_reply(
        &wire,
        &CompletionRequest::new("hello"),
        Mode::Streaming,
        frames
            .iter()
            .map(|frame| WireFrame::Text(frame.to_string())),
        Value::Null,
    )
}

/// The frames of one content block: its start, its deltas and its stop.
fn block(index: usize, start: Value, deltas: &[Value]) -> Vec<Value> {
    std::iter::once(json!({"type": "content_block_start", "index": index, "content_block": start}))
        .chain(
            deltas.iter().map(
                |delta| json!({"type": "content_block_delta", "index": index, "delta": delta}),
            ),
        )
        .chain([json!({"type": "content_block_stop", "index": index})])
        .collect()
}

/// A stream of `blocks` ending with `stop_reason`.
fn reply(blocks: Vec<Vec<Value>>, stop_reason: &str) -> Vec<Value> {
    std::iter::once(json!({"type": "message_start", "message": {
        "id": "msg_1", "type": "message", "role": "assistant", "model": CLAUDE_SONNET_4_6,
        "content": [], "stop_reason": null, "stop_sequence": null,
        "usage": {"input_tokens": 3, "output_tokens": 1}
    }}))
    .chain(blocks.into_iter().flatten())
    .chain([json!({"type": "message_delta",
        "delta": {"stop_reason": stop_reason, "stop_sequence": null},
        "usage": {"output_tokens": 5}})])
    .collect()
}

/// The provider item a decoded block holds.
fn item(content: &AssistantContent) -> Option<&Value> {
    match content {
        AssistantContent::Opaque(Opaque { item, .. }) => Some(item),
        content => content.native_item(),
    }
}

/// The streaming request body the [`Messages`](super::super::wire::Messages)
/// wire encodes — the shared typed request plus the streaming-only patches.
///
/// Read back off the encoded HTTP request rather than rebuilt here: the
/// wire's `encode` is the only statement of that body now, so a cell that
/// pins the body pins the thing that runs.
fn built_streaming_body(
    model: &str,
    request: CompletionRequest,
    strict_tools: bool,
) -> Result<Value, ProviderError> {
    use crate::wire::{Body, Mode, Wire};

    let wire =
        crate::providers::anthropic::wire::AnthropicConfig::new("test-key").completion(model);
    let wire = if strict_tools {
        wire.with_strict_tools()
    } else {
        wire
    };
    let request = <Completion as crate::wire::Operation>::prepare(request, &wire.describe())?;
    let encoded = wire.encode(request, Mode::Streaming)?;
    match encoded.request.body() {
        Body::Bytes(bytes) => Ok(serde_json::from_slice(bytes)?),
        Body::Multipart(_) => Err(ProviderError::request("the Messages endpoint takes JSON")),
    }
}

#[test]
fn test_streaming_tool_build_marks_final_combined_tool() {
    let request = CompletionRequest::new(RigMessage::user("Hi"))
        .max_tokens(64)
        .tools(vec![crate::completion::ToolDefinition {
            name: crate::message::ToolName::new("rig_tool").expect("tool name"),
            description: "Rig tool".to_string(),
            parameters: json!({"type": "object", "properties": {}}),
            annotations: Default::default(),
            strict: None,
            provenance: None,
        }])
        .additional_params(json!({
            "tools": [{
                "name": "provider_tool",
                "description": "Provider tool",
                "input_schema": {"type": "object"}
            }]
        }));
    let wire = AnthropicConfig::new("test-key")
        .completion(CLAUDE_SONNET_4_6)
        .with_prompt_caching();
    let body = streamed_body(&wire, request);
    let tools = body["tools"].as_array().expect("tools");
    assert_eq!(tools.len(), 2);
    assert!(tools[0].get("cache_control").is_none());
    assert_eq!(tools[1]["name"], "provider_tool");
    assert_eq!(tools[1]["cache_control"]["type"], "ephemeral");
}

/// The streaming body `wire` encodes for `request`.
fn streamed_body(
    wire: &crate::providers::anthropic::Messages,
    request: CompletionRequest,
) -> Value {
    use crate::wire::Wire;
    crate::test_utils::json_body(
        &wire
            .encode(request, Mode::Streaming)
            .expect("the request encodes")
            .request,
    )
}

#[test]
fn streaming_request_keeps_documents_after_leading_system_messages() {
    let request = CompletionRequest::from(vec![
        RigMessage::system("System prompt"),
        RigMessage::assistant("Earlier assistant turn"),
        RigMessage::system("Mid-conversation instruction"),
        RigMessage::user("Prompt"),
    ])
    .max_tokens(64)
    .documents(vec![RigDocument {
        id: "doc1".to_string(),
        text: "Document text.".to_string(),
        additional_props: Default::default(),
    }]);

    let body = built_streaming_body(CLAUDE_OPUS_4_8, request, false)
        .expect("streaming request body should build");

    assert_eq!(body["system"][0]["text"], "System prompt");
    assert_eq!(body["system"].as_array().map(Vec::len), Some(1));
    let messages = body["messages"]
        .as_array()
        .expect("messages should be array");
    // The misplaced mid-conversation instruction follows the user turn.
    assert_eq!(messages.len(), 4);
    assert_eq!(messages[3]["role"], "system");
    assert_eq!(messages[0]["role"], "user");
    assert!(
        messages[0].to_string().contains("<file id: doc1>"),
        "document message should follow top-level system: {messages:?}"
    );
    assert_eq!(messages[1]["role"], "assistant");
    assert_eq!(messages[2]["role"], "user");
    assert_eq!(
        messages
            .iter()
            .filter(|message| message.to_string().contains("<file id: doc1>"))
            .count(),
        1,
        "document message should appear exactly once: {messages:?}"
    );
}

#[test]
fn streaming_body_is_blocking_body_plus_stream_flag_and_carries_output_schema() {
    let schema: schemars::Schema = serde_json::from_value(json!({
        "title": "WeatherResponse",
        "type": "object",
        "properties": { "city": { "type": "string" } }
    }))
    .expect("schema should deserialize");

    let request = CompletionRequest::from(vec![
        RigMessage::system("You are helpful"),
        RigMessage::user("What's the weather?"),
    ])
    .temperature(0.5)
    .max_tokens(64)
    .output_schema(schema);

    let streaming_body = built_streaming_body(CLAUDE_OPUS_4_8, request.clone(), false)
        .expect("streaming request body should build");

    // The streaming endpoint flag is set.
    assert_eq!(streaming_body["stream"], serde_json::Value::Bool(true));

    // Regression: `output_schema` now reaches the streaming wire as
    // `output_config` (the hand-rolled body dropped it entirely, so this
    // assertion would have failed before the typed-request unification).
    assert_eq!(
        streaming_body["output_config"]["format"]["type"],
        "json_schema"
    );
    assert!(
        streaming_body["output_config"]["format"]["schema"].is_object(),
        "streaming body must carry the structured-output schema: {streaming_body}"
    );

    // Unification invariant: the streaming body is exactly the blocking body
    // (built via the same typed request) plus `stream: true`. Pins the two
    // wire formats together so a future edit can't reintroduce drift.
    let wire = crate::providers::anthropic::wire::AnthropicConfig::new("test-key")
        .completion(CLAUDE_OPUS_4_8);
    let mut expected = crate::test_utils::json_body(
        &crate::wire::Wire::encode(&wire, request, Mode::Unary)
            .expect("blocking request body should build")
            .request,
    );
    expected
        .as_object_mut()
        .expect("body is an object")
        .insert("stream".to_string(), serde_json::Value::Bool(true));

    assert_eq!(streaming_body, expected);
}

#[test]
fn streaming_body_drops_tool_choice_when_no_tools_are_advertised() {
    // The typed request serializes a caller-set `tool_choice` regardless of
    // whether tools are present, but the streaming path has always emitted
    // `tool_choice` *only* alongside a non-empty tool set (Anthropic rejects it
    // otherwise). A `tool_choice` set with no tools must not reach the wire.
    let request = CompletionRequest::new(RigMessage::user("Hi"))
        .max_tokens(64)
        .tool_choice(crate::message::ToolChoice::Auto);

    let body = built_streaming_body(CLAUDE_OPUS_4_8, request, false)
        .expect("streaming request body should build");

    assert!(
        body.get("tool_choice").is_none(),
        "tool_choice must be omitted when no tools are advertised: {body}"
    );
    assert!(body.get("tools").is_none());
}

/// Signature fragments concatenate onto the opening signature, as pi
/// assembles them, and the thinking item holds the whole block.
#[test]
fn thinking_assembles_its_text_and_signature_into_its_item() {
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
    let response = streamed(&frames).expect("the reply folds");
    let [AssistantContent::Reasoning(reasoning)] = response.choice.as_slice() else {
        panic!("one reasoning block: {:?}", response.choice);
    };
    assert_eq!(reasoning.text, "Let me think.");
    assert!(!reasoning.redacted);
    assert_eq!(
        item(&response.choice[0]),
        Some(
            &json!({"type": "thinking", "thinking": "Let me think.", "signature": "open-sig_end"})
        )
    );
}

#[test]
fn redacted_thinking_is_a_redacted_block_holding_its_payload() {
    let frames = reply(
        vec![block(
            0,
            json!({"type": "redacted_thinking", "data": "redacted_blob"}),
            &[],
        )],
        "end_turn",
    );
    let response = streamed(&frames).expect("the reply folds");
    let [AssistantContent::Reasoning(Reasoning { text, redacted, .. })] =
        response.choice.as_slice()
    else {
        panic!("one reasoning block: {:?}", response.choice);
    };
    assert!(text.is_empty() && *redacted);
    assert_eq!(
        item(&response.choice[0]),
        Some(&json!({"type": "redacted_thinking", "data": "redacted_blob"}))
    );
}

/// A call's item holds the input its fragments assembled, and keeps every
/// field the provider sent, `caller` included.
#[test]
fn a_call_assembles_its_input_into_its_item() {
    let frames = reply(
        vec![block(
            0,
            json!({"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {},
                "caller": {"type": "direct"}}),
            &[
                json!({"type": "input_json_delta", "partial_json": "{\"location\":"}),
                json!({"type": "input_json_delta", "partial_json": "\"Paris\"}"}),
            ],
        )],
        "tool_use",
    );
    let response = streamed(&frames).expect("the reply folds");
    let [AssistantContent::ToolCall(call)] = response.choice.as_slice() else {
        panic!("one call: {:?}", response.choice);
    };
    assert_eq!(call.id.to_string(), "toolu_1");
    assert_eq!(
        call.function.arguments_value(),
        json!({"location": "Paris"})
    );
    assert_eq!(
        item(&response.choice[0]),
        Some(
            &json!({"type": "tool_use", "id": "toolu_1", "name": "lookup",
            "input": {"location": "Paris"}, "caller": {"type": "direct"}})
        )
    );
    assert_eq!(response.stop(), StopReason::ToolUse);
}

/// A stream that never states its stop reason is truncated, whatever else
/// it ended with: a `message_delta` without one, or `message_stop` alone.
#[test]
fn a_stream_without_its_stop_reason_never_ends_successfully() {
    let mut frames = reply(
        vec![block(0, json!({"type": "text", "text": "partial"}), &[])],
        "end_turn",
    );
    if let Some(delta) = frames.last_mut() {
        delta["delta"]["stop_reason"] = Value::Null;
    }
    frames.push(json!({"type": "message_stop"}));
    assert!(matches!(streamed(&frames), Err(ProviderError::Truncated)));
}

#[test]
fn input_to_a_text_block_fails_the_reply() {
    let frames = reply(
        vec![block(
            0,
            json!({"type": "text", "text": ""}),
            &[json!({"type": "input_json_delta", "partial_json": "{}"})],
        )],
        "end_turn",
    );
    assert!(streamed(&frames).is_err());
}

/// Citations arrive as deltas onto a text block that opened with `null` or
/// an empty list, and land on its item in order.
#[test]
fn citation_deltas_land_on_the_text_item() {
    let citation = json!({"type": "char_location", "cited_text": "The grass is green.",
        "document_index": 0, "document_title": "Example", "start_char_index": 0,
        "end_char_index": 20});
    for opening in [json!(null), json!([])] {
        let frames = reply(
            vec![block(
                0,
                json!({"type": "text", "text": "", "citations": opening}),
                &[
                    json!({"type": "citations_delta", "citation": citation}),
                    json!({"type": "text_delta", "text": "the grass is green"}),
                ],
            )],
            "end_turn",
        );
        let response = streamed(&frames).expect("the reply folds");
        let [AssistantContent::Text(text)] = response.choice.as_slice() else {
            panic!("one text block: {:?}", response.choice);
        };
        assert_eq!(text.text, "the grass is green");
        assert_eq!(
            response.choice[0]
                .native_item()
                .and_then(|item| item.get("citations")),
            Some(&json!([citation]))
        );
    }
}

/// pi's fallback rule: a leading `fallback` block marks the model that
/// took over and never replays; one after output began fails the reply.
#[test]
fn a_fallback_block_is_kept_first_and_an_error_after_output() {
    let fallback = json!({"type": "fallback", "model": "claude-opus-4-8"});
    let text = json!({"type": "text", "text": ""});
    let leading = streamed(&reply(
        vec![
            block(0, fallback.clone(), &[]),
            block(
                1,
                text.clone(),
                &[json!({"type": "text_delta", "text": "hi"})],
            ),
        ],
        "end_turn",
    ))
    .expect("a leading fallback is legal");
    assert!(matches!(
        leading.choice.first(),
        Some(AssistantContent::Opaque(Opaque { replay: false, .. }))
    ));
    let late = streamed(&reply(
        vec![
            block(0, text, &[json!({"type": "text_delta", "text": "hi"})]),
            block(1, fallback, &[]),
        ],
        "end_turn",
    ));
    assert!(late.is_err(), "{late:?}");
}

/// Classification is the only policy site. An unmodeled *top-level* event
/// type is `Unknown` (driver: warn + skip); a `ping` is Known; and a known
/// tag whose payload this client cannot decode is `Corrupt`, never silently
/// demoted to an ignorable unknown. An unmodeled *nested* delta type is
/// Known and lands in its item.
#[test]
fn classify_dispatches_on_the_known_event_list() {
    let adapter = adapter();

    let frame = WireFrame::Text(r#"{"type":"something_new_from_anthropic","field":"x"}"#.into());
    assert!(matches!(
        adapter.classify(frame),
        crate::wire::WireEvent::Unknown { event_type, .. }
            if event_type == "something_new_from_anthropic"
    ));

    let frame = WireFrame::Text(r#"{"type":"ping"}"#.into());
    assert!(matches!(
        adapter.classify(frame),
        crate::wire::WireEvent::Known(event) if event.kind() == "ping"
    ));

    let frame = WireFrame::Text("{not json".into());
    assert!(matches!(
        adapter.classify(frame),
        crate::wire::WireEvent::Corrupt(_)
    ));
}

/// A terminal `message_delta` carrying only the output count (Anthropic's
/// older shape, and Messages gateways) keeps `message_start`'s cache
/// counters, so input still counts the cached prefix: 10 uncached, 6 read
/// and 4 written.
#[test]
fn cache_usage_from_message_start_survives_output_only_terminal_delta() {
    let frames = [
        r#"{"type":"message_start","message":{"id":"msg_1","role":"assistant","content":[],"model":"claude-sonnet-4-6","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":0,"cache_creation_input_tokens":4,"cache_read_input_tokens":6,"cache_creation":{"ephemeral_1h_input_tokens":3,"ephemeral_5m_input_tokens":1}}}}"#,
        r#"{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":3}}"#,
    ];
    let decoded = crate::driver::feed_frames!(
        MessagesDecoder::new(Quirks::anthropic()),
        document::Message::default(),
        "anthropic",
        frames.map(|frame| WireFrame::Text(frame.to_owned()))
    );
    let response = decoded.outcome.expect("the message_delta ends the reply");
    assert_eq!(response.usage.input_tokens, Some(10 + 6 + 4));
    assert_eq!(response.usage.cache_creation_input_tokens, Some(4));
    assert_eq!(response.usage.cached_input_tokens, Some(6));
    assert_eq!(response.usage.output_tokens, Some(3));
    assert_eq!(response.usage.total_tokens, Some(23));
    let usage = &response.raw["usage"];
    assert_eq!(usage["cache_creation_input_tokens"], 4);
    assert_eq!(usage["cache_read_input_tokens"], 6);
    assert_eq!(usage["cache_creation"]["ephemeral_1h_input_tokens"], 3);
}

/// A `content_block_delta` whose `delta` omits `type` is malformed, not
/// novel: silently skipping it would turn a compat gateway's untagged
/// text delta into a successful *empty* completion, so it fails the reply.
/// So does a known delta whose text is not text, since the
/// block is built from it.
#[test]
fn a_delta_without_its_type_or_text_fails_the_reply() {
    for delta in [
        json!({"text": "hello"}),
        json!({"type": "text_delta", "text": 42}),
    ] {
        let frames = reply(
            vec![block(
                0,
                json!({"type": "text", "text": ""}),
                std::slice::from_ref(&delta),
            )],
            "end_turn",
        );
        assert!(streamed(&frames).is_err(), "{delta}");
    }
}

/// Bedrock-compat quirk: `message_start` without a message body is a
/// Known no-op, not a corrupt frame.
#[test]
fn message_start_with_null_message_is_a_known_noop() {
    let decoded = decode([classified(r#"{"type":"message_start","message":null}"#)]);
    assert!(
        decoded.events().is_empty(),
        "a message-less message_start is a no-op"
    );
}

#[cfg(not(target_family = "wasm"))]
mod terminal_emission {
    use super::super::super::completion::CLAUDE_SONNET_4_6;
    use crate::providers::anthropic::wire::AnthropicConfig;
    use crate::streaming::{Item, StreamEvent};
    use crate::test_utils::MockStreamingClient;
    use futures::StreamExt;

    const MESSAGE_START: &str = r#"{"type":"message_start","message":{"id":"msg_1","role":"assistant","content":[],"model":"claude-sonnet-4-6","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":5,"output_tokens":0}}}"#;
    const TEXT_START: &str =
        r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#;
    const TEXT_DELTA: &str =
        r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}"#;
    const MESSAGE_DELTA: &str = r#"{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":3}}"#;

    fn sse(frames: &[&str]) -> bytes::Bytes {
        bytes::Bytes::from(
            frames
                .iter()
                .map(|frame| format!("data: {frame}\n\n"))
                .collect::<String>(),
        )
    }

    /// The texts the stream yielded, whether an error item came, and what
    /// it finished with.
    async fn collect(
        sse_bytes: bytes::Bytes,
    ) -> (
        Vec<String>,
        bool,
        Result<crate::completion::CompletionResponse, crate::error::ProviderError>,
    ) {
        let bound = crate::driver::Model::new(
            AnthropicConfig::new("test-key").completion(CLAUDE_SONNET_4_6),
            MockStreamingClient { sse_bytes },
        );
        let request = crate::completion::CompletionRequest::new("hello");
        let stream = bound.stream(request).expect("stream should open");
        drain(stream).await
    }

    async fn drain(
        mut stream: crate::streaming::Streamed<crate::operation::Completion>,
    ) -> (
        Vec<String>,
        bool,
        Result<crate::completion::CompletionResponse, crate::error::ProviderError>,
    ) {
        let mut texts = Vec::new();
        let mut saw_error = false;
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
        use crate::test_utils::SequencedStreamingHttpClient;

        // A transport failure injected into the byte stream after some
        // content must be forwarded and must not be papered over with a
        // synthesized end.
        let bound = crate::driver::Model::new(
            AnthropicConfig::new("test-key").completion(CLAUDE_SONNET_4_6),
            SequencedStreamingHttpClient::new(vec![
                Ok(sse(&[MESSAGE_START, TEXT_START, TEXT_DELTA])),
                Err(crate::http_client::Error::non_success_with_details(
                    http::StatusCode::BAD_GATEWAY,
                    http::HeaderMap::new(),
                    "connection reset".to_string(),
                )),
            ]),
        );
        let request = crate::completion::CompletionRequest::new("hello");
        let stream = bound.stream(request).expect("stream should open");
        let (texts, saw_error, finished) = drain(stream).await;

        assert_eq!(texts, ["hi"]);
        assert!(saw_error, "the transport failure must reach the consumer");
        assert!(finished.is_err(), "a failed stream has no response");
    }

    /// `input_tokens` precedence between `message_start` and the terminal
    /// `message_delta`, across all three wire splits at once.
    ///
    /// Not a cassette test: one recording can only witness whichever split
    /// the endpoint it was recorded against happens to use, and the defect
    /// here is the *precedence rule* relating three of them — the gateway
    /// split, Anthropic proper, and the inverse. The gateway split is also
    /// covered end-to-end by the recorded
    /// `anthropic::cassette::streaming::gateway_reports_input_tokens_on_message_delta`;
    /// this pins the two cases a single recording structurally cannot show
    /// beside it.
    #[tokio::test]
    async fn input_tokens_prefer_the_terminal_delta_and_fall_back_to_message_start() {
        fn message_start(input_tokens: usize) -> String {
            format!(
                r#"{{"type":"message_start","message":{{"id":"msg_1","role":"assistant","content":[],"model":"claude-sonnet-4-6","stop_reason":null,"stop_sequence":null,"usage":{{"input_tokens":{input_tokens},"output_tokens":0}}}}}}"#
            )
        }
        fn message_delta(input_tokens: usize) -> String {
            format!(
                r#"{{"type":"message_delta","delta":{{"stop_reason":"end_turn","stop_sequence":null}},"usage":{{"input_tokens":{input_tokens},"output_tokens":3}}}}"#
            )
        }

        for (start, delta, expected, case) in [
            // OpenRouter's Anthropic Messages shape: `message_start`
            // reports a placeholder zero and the real prompt size lands on
            // the terminal `message_delta`.
            (
                message_start(0),
                message_delta(9),
                9,
                "a gateway reporting the prompt size on message_delta must reach the consumer",
            ),
            // A delta that omits `input_tokens` entirely — the Bedrock-compat
            // and older/leaner shapes. (Not current Anthropic, which sends
            // the count on both frames; that case is the one below, since
            // the two always agree.)
            (
                message_start(5),
                MESSAGE_DELTA.to_owned(),
                5,
                "a delta without input_tokens falls back to message_start",
            ),
            // Anthropic proper: both frames carry the same count.
            (
                message_start(5),
                message_delta(5),
                5,
                "agreeing frames report that count",
            ),
            // The inverse split: a zero on the delta must not erase the
            // real count `message_start` already gave us.
            (
                message_start(5),
                message_delta(0),
                5,
                "a zero on the delta must not erase the message_start count",
            ),
        ] {
            let (_texts, _saw_error, finished) =
                collect(sse(&[&start, TEXT_START, TEXT_DELTA, &delta])).await;

            let response = finished.expect("the turn must complete");
            assert_eq!(response.usage.input_tokens, Some(expected), "{case}");
        }
    }

    /// A gateway that zeroes the input on the terminal `message_delta` keeps
    /// the `message_start` count: the usage is the decoder's end, not each
    /// frame's raw snapshot.
    #[tokio::test]
    async fn a_zeroed_terminal_input_keeps_the_start_count() {
        const ZEROED_DELTA: &str = r#"{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"input_tokens":0,"output_tokens":3}}"#;
        let usage = crate::driver::tests::reply_usage(
            AnthropicConfig::new("test-key").completion(CLAUDE_SONNET_4_6),
            MockStreamingClient {
                sse_bytes: sse(&[
                    MESSAGE_START,
                    TEXT_START,
                    TEXT_DELTA,
                    ZEROED_DELTA,
                    r#"{"type":"message_stop"}"#,
                ]),
            },
            crate::wire::Mode::Streaming,
        )
        .await;
        assert_eq!(usage.input_tokens, Some(5));
    }

    /// The first error a 200 stream carrying `frames` yields, with
    /// `request-id: req_stream` on the reply.
    async fn in_band_error(frames: &[&str]) -> anyhow::Result<crate::error::ProviderError> {
        let mut headers = http::HeaderMap::new();
        headers.insert(
            http::header::CONTENT_TYPE,
            http::HeaderValue::from_static("text/event-stream"),
        );
        headers.insert("request-id", http::HeaderValue::from_static("req_stream"));
        let bound = crate::driver::Model::new(
            AnthropicConfig::new("test-key").completion(CLAUDE_SONNET_4_6),
            crate::test_utils::NonSuccessStreamingClient {
                status: http::StatusCode::OK,
                headers,
                body: sse(frames),
            },
        );
        let mut stream = bound.stream(crate::completion::CompletionRequest::new("hello"))?;
        while let Some(item) = stream.next().await {
            if let Err(error) = item {
                return Ok(error);
            }
        }
        anyhow::bail!("the stream yielded no error")
    }

    const OVERLOADED: &str =
        r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#;

    /// An `overloaded_error` event mid-stream is the same transient
    /// condition as the same envelope on an HTTP 529 or 503, so it gets the
    /// same retry verdict.
    ///
    /// Not a cassette test: an overload is a transient server condition that
    /// cannot be recorded on demand, and the defect is the verdict the
    /// envelope gets, which a hand-written frame pins exactly.
    #[tokio::test]
    async fn an_in_band_overloaded_event_is_retryable_like_its_http_rejection() -> anyhow::Result<()>
    {
        let error = in_band_error(&[MESSAGE_START, TEXT_START, TEXT_DELTA, OVERLOADED]).await?;
        let rejected = crate::error::ProviderError::from_http_response(
            http::StatusCode::SERVICE_UNAVAILABLE,
            OVERLOADED,
        );
        anyhow::ensure!(rejected.is_retryable(), "the HTTP rejection is retryable");
        anyhow::ensure!(
            error.is_retryable(),
            "the same envelope in-band must be retryable too: {error:?}"
        );
        let report = error.report();
        anyhow::ensure!(report.retryable, "the report must agree: {report:?}");
        anyhow::ensure!(
            report.code.as_deref() == Some("overloaded_error"),
            "the envelope's code is reported: {report:?}"
        );
        Ok(())
    }
}

/// One sample per known Messages event: a new event fails here until it
/// has a sample.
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
            .position(|kind| *kind == event.kind())
            .unwrap_or(usize::MAX)
    };
    crate::test_utils::history::assert_every_variant(&samples, index, KNOWN_EVENT_TYPES.len());
}

/// An item type rig has never seen, and a field it has never seen on a
/// known item, survive decoding whole and streamed, and go back verbatim
/// to the model that produced them.
#[test]
fn an_invented_item_and_field_survive_decode_and_same_model_replay() {
    use crate::wire::{Operation, Wire};

    let invented = json!({"type": "frobnicate", "payload": {"x": 1}});
    let text = json!({"type": "text", "text": "hi", "sparkle": true});
    let wire = AnthropicConfig::new("test-key").completion(CLAUDE_SONNET_4_6);
    let whole = json!({
        "type": "message", "id": "msg_1", "role": "assistant", "model": CLAUDE_SONNET_4_6,
        "content": [invented, text], "stop_reason": "end_turn", "stop_sequence": null,
        "usage": {"input_tokens": 3, "output_tokens": 1}
    });
    let unary = crate::test_utils::decode_reply(
        &wire,
        &CompletionRequest::new("hello"),
        Mode::Unary,
        [WireFrame::Text(whole.to_string())],
        whole.clone(),
    )
    .expect("the whole reply folds");
    let stream = streamed(&reply(
        vec![
            block(0, invented.clone(), &[]),
            block(
                1,
                json!({"type": "text", "text": "", "sparkle": true}),
                &[json!({"type": "text_delta", "text": "hi"})],
            ),
        ],
        "end_turn",
    ))
    .expect("the stream folds");
    assert_eq!(unary.message(), stream.message());

    for response in [unary, stream] {
        let turn = response.message().expect("an assistant turn");
        let request = CompletionRequest::from(vec![
            RigMessage::user("hello"),
            turn,
            RigMessage::user("again"),
        ]);
        let request = Completion::prepare(request, &wire.describe()).expect("the history adapts");
        let encoded = wire
            .encode(request, Mode::Unary)
            .expect("the request encodes");
        let body = crate::test_utils::json_body(&encoded.request);
        assert_eq!(body["messages"][1]["content"], json!([invented, text]));
    }
}

/// The response the whole message `message` folds into on the Anthropic
/// wire.
fn whole(message: Value) -> Result<crate::completion::CompletionResponse, ProviderError> {
    let wire = AnthropicConfig::new("test-key").completion(CLAUDE_SONNET_4_6);
    crate::test_utils::decode_reply(
        &wire,
        &CompletionRequest::new("hello"),
        Mode::Unary,
        [WireFrame::Text(message.to_string())],
        Value::Null,
    )
}

/// A reply with no content folds the same whole or streamed, whatever its
/// stop reason: pi accepts empty content, and the stop reason decides how
/// the turn ends.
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
        let streamed = streamed(&reply(vec![], reason)).map(|response| response.stop());
        let whole = whole(json!({
            "type": "message", "id": "msg_1", "role": "assistant", "model": CLAUDE_SONNET_4_6,
            "content": [], "stop_reason": reason, "stop_sequence": null,
            "usage": {"input_tokens": 3, "output_tokens": 5}
        }))
        .map(|response| response.stop());
        assert!(streamed.is_ok(), "{reason}: {streamed:?}");
        assert_eq!(
            whole.as_ref().ok(),
            streamed.as_ref().ok(),
            "{reason}: {whole:?}"
        );
    }
}

/// Anthropic A6: a stop reason states every block still open complete, as
/// pi keeps a signature whatever `content_block_stop` did: thinking whose
/// stop never came keeps its signed item, and so does a call whose input is
/// whole. A call whose input is still cut stays open, and the end of the
/// reply closes it unfinished.
#[test]
fn a_stop_reason_states_every_open_block_complete() {
    let without_stops = |reason: &str, input: &str| {
        let mut frames = reply(Vec::new(), reason);
        let end = frames.pop().expect("the message_delta");
        frames.extend([
            json!({"type": "content_block_start", "index": 0,
                "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
            json!({"type": "content_block_delta", "index": 0,
                "delta": {"type": "thinking_delta", "thinking": "plan"}}),
            json!({"type": "content_block_delta", "index": 0,
                "delta": {"type": "signature_delta", "signature": "sig"}}),
            json!({"type": "content_block_start", "index": 1,
                "content_block": {"type": "tool_use", "id": "toolu_a", "name": "f", "input": {}}}),
            json!({"type": "content_block_delta", "index": 1,
                "delta": {"type": "input_json_delta", "partial_json": input}}),
            end,
        ]);
        frames
    };
    let response = streamed(&without_stops("tool_use", "{\"x\":1}")).expect("the reply folds");
    assert_eq!(response.stop(), StopReason::ToolUse);
    assert_eq!(
        item(&response.choice[0]),
        Some(&json!({"type": "thinking", "thinking": "plan", "signature": "sig"}))
    );
    assert_eq!(
        item(&response.choice[1]),
        Some(&json!({"type": "tool_use", "id": "toolu_a", "name": "f", "input": {"x": 1}}))
    );

    let cut = streamed(&without_stops("max_tokens", "{\"x\":")).expect("the reply folds");
    assert_eq!(cut.stop(), StopReason::Length);
    assert!(item(&cut.choice[0]).is_some(), "{:?}", cut.choice);
    assert!(item(&cut.choice[1]).is_none(), "{:?}", cut.choice);
    let unfinished = streamed(&without_stops("tool_use", "{\"x\":")).expect("the reply folds");
    assert!(unfinished.stop().is_failure(), "{:?}", unfinished.stop());
}

/// A call the output limit cut before its `content_block_stop` is one of
/// the reply's unfinished calls, whatever its input: none yet, or a whole
/// object whose block never closed.
#[test]
fn a_call_left_open_at_max_tokens_is_unfinished() {
    for input in [None, Some("{\"x\":1}")] {
        let mut frames = reply(Vec::new(), "max_tokens");
        let end = frames.pop().expect("the message_delta");
        frames.push(json!({"type": "content_block_start", "index": 0,
            "content_block": {"type": "tool_use", "id": "toolu_a", "name": "f", "input": {}}}));
        frames.extend(input.map(|input| {
            json!({"type": "content_block_delta", "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": input}})
        }));
        frames.push(end);
        let cut = streamed(&frames).expect("the reply folds");
        let unfinished: Vec<String> = cut
            .unfinished_calls()
            .map(|call| call.id.to_string())
            .collect();
        assert_eq!(unfinished, ["toolu_a"], "{input:?}: {:?}", cut.choice);
    }
}

/// A gateway that skips `content_block_start` (seen on Anthropic-format
/// dialects) still streams the block: its first delta opens it.
#[test]
fn a_delta_for_a_block_that_never_started_opens_it() {
    let frames = reply(
        vec![vec![
            json!({"type": "content_block_delta", "index": 0,
                "delta": {"type": "text_delta", "text": "hi"}}),
            json!({"type": "content_block_stop", "index": 0}),
        ]],
        "end_turn",
    );
    let response = streamed(&frames).expect("the reply decodes");
    assert!(
        matches!(response.choice.as_slice(), [AssistantContent::Text(text)] if text.text == "hi"),
        "{:?}",
        response.choice
    );
}

// Progress-update thinking blocks, in the documented shape of a turn that
// answers a `tool_result` on Claude Opus 5.5: a reasoning block, a
// progress-update block, then the `tool_use` it introduces. Both thinking
// blocks are empty unless the display shows updates. No recording holds a
// progress-update block, so the shapes are built here.
// Source: <https://platform.claude.com/docs/en/build-with-claude/thinking#progress-updates>

const PROGRESS_UPDATE_TEXT: &str = "Confirmed the retry path never refreshes the expired token. Editing auth.py to add the refresh call.";

fn progress_update_content(update_text: &str) -> Value {
    json!([
        {"type": "thinking", "thinking": "", "signature": "EqMBCkYICxIM-reasoning"},
        {"type": "thinking", "thinking": update_text, "signature": "Es8CCkYICxIM-update"},
        {
            "type": "tool_use",
            "id": "toolu_01D7FLrfh4GYq7yT1ULFeyMV",
            "name": "edit_file",
            "input": {"path": "auth.py", "content": "..."}
        }
    ])
}

/// The turn decoded from the whole message or its stream on Opus 5.5.
fn progress_update_reply(update_text: &str, mode: Mode) -> crate::completion::CompletionResponse {
    let wire = AnthropicConfig::new("test-key").completion(CLAUDE_OPUS_5_5);
    let frames: Vec<Value> = match mode {
        Mode::Unary => vec![json!({
            "type": "message", "id": "msg_progress", "model": CLAUDE_OPUS_5_5,
            "role": "assistant", "content": progress_update_content(update_text),
            "stop_reason": "tool_use", "stop_sequence": null,
            "usage": {"input_tokens": 120, "output_tokens": 80}
        })],
        _ => {
            let thinking = |index, text: &str, signature: &str| {
                block(
                    index,
                    json!({"type": "thinking", "thinking": "", "signature": ""}),
                    &[
                        json!({"type": "thinking_delta", "thinking": text}),
                        json!({"type": "signature_delta", "signature": signature}),
                    ],
                )
            };
            std::iter::once(json!({"type": "message_start", "message": {
                "type": "message", "id": "msg_progress", "model": CLAUDE_OPUS_5_5,
                "role": "assistant", "content": [], "stop_reason": null, "stop_sequence": null,
                "usage": {"input_tokens": 120, "output_tokens": 1}
            }}))
            .chain(thinking(0, "", "EqMBCkYICxIM-reasoning"))
            .chain(thinking(1, update_text, "Es8CCkYICxIM-update"))
            .chain(block(
                2,
                json!({"type": "tool_use", "id": "toolu_01D7FLrfh4GYq7yT1ULFeyMV",
                    "name": "edit_file", "input": {}}),
                &[json!({"type": "input_json_delta",
                    "partial_json": "{\"path\": \"auth.py\", \"content\": \"...\"}"})],
            ))
            .chain([
                json!({"type": "message_delta",
                    "delta": {"stop_reason": "tool_use", "stop_sequence": null},
                    "usage": {"output_tokens": 80}}),
                json!({"type": "message_stop"}),
            ])
            .collect()
        }
    };
    crate::test_utils::decode_reply(
        &wire,
        &CompletionRequest::new("hello"),
        mode,
        frames
            .iter()
            .map(|frame| WireFrame::Text(frame.to_string())),
        Value::Null,
    )
    .expect("the reply folds")
}

/// Both thinking blocks survive decoding unmerged and in
/// order, whole and streamed, under either display, and the turn replays to
/// its model exactly as received.
#[test]
fn progress_update_blocks_survive_decoding_and_replay_under_every_display() {
    use crate::wire::{Operation, Wire};

    let wire = AnthropicConfig::new("test-key").completion(CLAUDE_OPUS_5_5);
    for update_text in ["", PROGRESS_UPDATE_TEXT] {
        for mode in [Mode::Unary, Mode::Streaming] {
            let response = progress_update_reply(update_text, mode);
            let items: Vec<Value> = response.choice.iter().filter_map(item).cloned().collect();
            assert_eq!(
                Value::Array(items),
                progress_update_content(update_text),
                "{mode:?}: each block decodes as received"
            );
            let turn = response.message().expect("an assistant turn");
            let mut request = CompletionRequest::from(vec![
                RigMessage::user("The login test fails after an hour of uptime."),
                turn,
            ]);
            request.chat_history.push(
                RigMessage::tool_result(
                    crate::message::CallId::from_wire("toolu_01D7FLrfh4GYq7yT1ULFeyMV"),
                    crate::message::ToolName::new("edit_file").expect("a tool name"),
                    "saved",
                )
                .into(),
            );
            request.tools = vec![
                crate::completion::ToolDefinition {
                    name: crate::message::ToolName::new("edit_file").expect("a tool name"),
                    description: "Edit a file.".to_owned(),
                    parameters: json!({"type": "object", "properties": {}}),
                    annotations: Default::default(),
                    strict: None,
                    provenance: None,
                }
                .into(),
            ];
            let request =
                Completion::prepare(request, &wire.describe()).expect("the history adapts");
            let encoded = wire
                .encode(request, Mode::Unary)
                .expect("the request encodes");
            let body = crate::test_utils::json_body(&encoded.request);
            assert_eq!(
                body["messages"][1]["content"],
                progress_update_content(update_text),
                "the {mode:?} turn replays exactly as received"
            );
        }
    }
}

/// One cited claim per text block, one block per location kind Anthropic
/// documents, plus a kind rig does not know. Hand-built: the recordings
/// carry only the character, page and web search kinds.
fn cited_blocks() -> Vec<(&'static str, Value)> {
    vec![
        (
            "The grass is green.",
            json!({"type": "char_location", "cited_text": "The grass is green.",
                "document_index": 0, "document_title": "Lawn", "start_char_index": 0,
                "end_char_index": 20, "file_id": "file_1"}),
        ),
        (
            "Pages two and three.",
            json!({"type": "page_location", "cited_text": "Two. Three.",
                "document_index": 1, "document_title": null, "start_page_number": 2,
                "end_page_number": 4}),
        ),
        (
            "Block one.",
            json!({"type": "content_block_location", "cited_text": "One.",
                "document_index": 2, "document_title": "Blocks", "start_block_index": 1,
                "end_block_index": 2}),
        ),
        (
            "Café opens at nine.",
            json!({"type": "search_result_location", "cited_text": "Opens 9am.",
                "source": "https://example.com/cafe", "title": "Café", "search_result_index": 3,
                "start_block_index": 0, "end_block_index": 1}),
        ),
        (
            "Rust 2.0 shipped.",
            json!({"type": "web_search_result_location", "cited_text": "Rust 2.0 is out.",
                "url": "https://example.com/rust", "title": "Rust", "encrypted_index": "Eo8B"}),
        ),
        (
            "Unknown.",
            json!({"type": "frobnicate_location", "cited_text": "?"}),
        ),
    ]
}

/// The sources [`cited_blocks`] resolve to, block by block.
fn expected_sources() -> Vec<Vec<Source>> {
    let document = |index, within| SourceLocation::Document {
        index: Some(index),
        id: None,
        within: Some(within),
    };
    vec![
        vec![
            Source::new(SourceLocation::Document {
                index: Some(0),
                id: Some("file_1".to_owned()),
                within: Some(DocumentRange::Chars(0..20)),
            })
            .title("Lawn")
            .cited_text("The grass is green."),
        ],
        vec![Source::new(document(1, DocumentRange::Pages(2..4))).cited_text("Two. Three.")],
        vec![
            Source::new(document(2, DocumentRange::Blocks(1..2)))
                .title("Blocks")
                .cited_text("One."),
        ],
        vec![
            Source::new(SourceLocation::SearchResult {
                index: 3,
                source: "https://example.com/cafe".to_owned(),
                blocks: Some(0..1),
            })
            .title("Café")
            .cited_text("Opens 9am."),
        ],
        vec![
            Source::new(SourceLocation::Url {
                url: "https://example.com/rust".to_owned(),
            })
            .title("Rust")
            .cited_text("Rust 2.0 is out."),
        ],
        vec![],
    ]
}

/// Each block's text and its citations' sources and spans.
fn citations_of(
    response: &crate::completion::CompletionResponse,
) -> Vec<(String, Vec<(Option<std::ops::Range<usize>>, Vec<Source>)>)> {
    response
        .choice
        .iter()
        .filter_map(|content| match content {
            AssistantContent::Text(text) => Some((
                text.text.clone(),
                text.citations()
                    .iter()
                    .map(|citation| {
                        (
                            citation.span.map(|span| span.range()),
                            citation.sources.clone(),
                        )
                    })
                    .collect(),
            )),
            _ => None,
        })
        .collect()
}

/// Every documented location kind decodes to a whole-block citation with
/// its source, title and quoted passage, the same unary and streamed on
/// every dialect, with the citations streamed before the text they cite.
/// The provider's JSON stays in the native item, `encrypted_index`
/// included.
#[test]
fn every_citation_kind_resolves_the_same_unary_and_streamed() {
    use crate::providers::anthropic::wire::{ANTHROPIC, MINIMAX, MOONSHOT, XIAOMIMIMO, ZAI};

    let blocks = cited_blocks();
    let expected: Vec<_> = blocks
        .iter()
        .zip(expected_sources())
        .map(|((text, _), sources)| {
            let cited = (!sources.is_empty()).then_some((None, sources));
            ((*text).to_owned(), cited.into_iter().collect::<Vec<_>>())
        })
        .collect();
    let frames = reply(
        blocks
            .iter()
            .enumerate()
            .map(|(index, (text, citation))| {
                block(
                    index,
                    json!({"type": "text", "text": "", "citations": null}),
                    &[
                        json!({"type": "citations_delta", "citation": citation}),
                        json!({"type": "text_delta", "text": text}),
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
        let whole = json!({
            "type": "message", "id": "msg_1", "role": "assistant", "model": model,
            "content": blocks.iter().map(|(text, citation)| json!({
                "type": "text", "text": text, "citations": [citation]
            })).collect::<Vec<_>>(),
            "stop_reason": "end_turn", "stop_sequence": null,
            "usage": {"input_tokens": 3, "output_tokens": 1}
        });
        let wire = AnthropicConfig::with_key(dialect, "test-key").completion(model);
        let decoded = |mode, frames: Vec<WireFrame>| {
            crate::test_utils::decode_reply(
                &wire,
                &CompletionRequest::new("hello"),
                mode,
                frames,
                whole.clone(),
            )
            .expect("the reply folds")
        };
        let unary = decoded(Mode::Unary, vec![WireFrame::Text(whole.to_string())]);
        let stream = decoded(
            Mode::Streaming,
            frames
                .iter()
                .map(|frame| WireFrame::Text(frame.to_string()))
                .collect(),
        );
        assert_eq!(citations_of(&unary), expected, "{}", dialect.name);
        assert_eq!(citations_of(&stream), expected, "{}", dialect.name);
        for response in [&unary, &stream] {
            for (content, (_, citation)) in response.choice.iter().zip(&blocks) {
                assert_eq!(
                    content.native_item().and_then(|item| item.get("citations")),
                    Some(&json!([citation])),
                    "{}",
                    dialect.name
                );
            }
        }
    }
}

/// A citation missing the field that names its source is left to the
/// native item; the reply still decodes.
#[test]
fn a_citation_without_its_source_stays_native() {
    for citation in [
        json!({"type": "web_search_result_location", "cited_text": "x"}),
        json!({"type": "search_result_location", "cited_text": "x", "search_result_index": 0}),
        json!("not an object"),
    ] {
        let response = streamed(&reply(
            vec![block(
                0,
                json!({"type": "text", "text": "Claim."}),
                &[json!({"type": "citations_delta", "citation": citation})],
            )],
            "end_turn",
        ))
        .expect("the stream folds");
        let [AssistantContent::Text(text)] = response.choice.as_slice() else {
            panic!("one text block: {:?}", response.choice);
        };
        assert!(text.citations().is_empty(), "{citation}");
        assert_eq!(
            response.choice[0]
                .native_item()
                .and_then(|item| item.get("citations")),
            Some(&json!([citation]))
        );
    }
}

/// A citation without a quoted passage or a title still resolves to its
/// source, with neither set, whether it opens with its text block or
/// streams in after it.
#[test]
fn a_citation_without_its_passage_or_title_still_cites_its_source() {
    let citation = json!({"type": "web_search_result_location",
        "url": "https://example.com/rust"});
    let expected = vec![(
        "Rust 2.0 shipped.".to_owned(),
        vec![(
            None,
            vec![Source::new(SourceLocation::Url {
                url: "https://example.com/rust".to_owned(),
            })],
        )],
    )];
    let opened = reply(
        vec![block(
            0,
            json!({"type": "text", "text": "", "citations": [citation]}),
            &[json!({"type": "text_delta", "text": "Rust 2.0 shipped."})],
        )],
        "end_turn",
    );
    let delta = reply(
        vec![block(
            0,
            json!({"type": "text", "text": ""}),
            &[
                json!({"type": "citations_delta", "citation": citation}),
                json!({"type": "text_delta", "text": "Rust 2.0 shipped."}),
            ],
        )],
        "end_turn",
    );
    for frames in [opened, delta] {
        let response = streamed(&frames).expect("the stream folds");
        assert_eq!(citations_of(&response), expected);
    }
}

/// Each block of a whole reply must name its `type`, as each streamed one
/// does; one that does not fails the reply.
#[test]
fn a_whole_reply_block_without_a_type_fails_the_reply() {
    let wire = AnthropicConfig::new("test-key").completion(CLAUDE_SONNET_4_6);
    let whole = json!({
        "type": "message", "id": "msg_1", "role": "assistant", "model": CLAUDE_SONNET_4_6,
        "content": [{"text": "hi"}], "stop_reason": "end_turn", "stop_sequence": null,
        "usage": {"input_tokens": 3, "output_tokens": 1}
    });
    let decoded = crate::test_utils::decode_reply(
        &wire,
        &CompletionRequest::new("hello"),
        Mode::Unary,
        [WireFrame::Text(whole.to_string())],
        whole.clone(),
    );
    assert!(
        matches!(&decoded, Err(ProviderError::Response(message)) if message.contains("block 0 has no string `type`")),
        "{decoded:?}"
    );
}

/// The cost of the reply `frames` stream on a dialect with `quirks`, for
/// a request naming `requested`.
fn cost_of(quirks: Quirks, requested: &str, frames: &[Value]) -> Option<crate::completion::Cost> {
    let origin = crate::message::Origin::new(
        crate::providers::anthropic::wire::MESSAGES_API,
        "anthropic",
        requested,
    );
    let fold = crate::operation::ReplyFold::new(origin);
    let reassembler = Some(document::Message::default());
    let frames = frames.iter().map(|json| WireFrame::Text(json.to_string()));
    let decoded = crate::driver::Reply::new(fold, MessagesDecoder::new(quirks), reassembler)
        .decode(frames, "anthropic", Value::Null);
    let response = match decoded.outcome {
        Ok(response) => response,
        Err(error) => panic!("the reply ends: {error}"),
    };
    response.usage.cost
}

/// The cost of a whole Claude Opus 5.5 message reporting `usage`, decoded
/// on a dialect with `quirks`.
fn priced(quirks: Quirks, usage: Value) -> Option<crate::completion::Cost> {
    let message = json!({"type": "message", "id": "msg", "role": "assistant", "content": [],
        "model": CLAUDE_OPUS_5_5, "stop_reason": "end_turn", "usage": usage});
    cost_of(quirks, CLAUDE_OPUS_5_5, &[message])
}

/// The default decoder is Anthropic's own, which prices each write
/// lifetime.
#[test]
fn the_default_decoder_prices_each_cache_lifetime() {
    let split = json!({"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 22_002});
    let message = json!({"type": "message", "id": "msg", "role": "assistant", "content": [],
        "model": CLAUDE_OPUS_5_5, "stop_reason": "end_turn", "usage": written(22_002, split)});
    let origin = crate::message::Origin::new(
        crate::providers::anthropic::wire::MESSAGES_API,
        "anthropic",
        CLAUDE_OPUS_5_5,
    );
    let fold = crate::operation::ReplyFold::new(origin);
    let decoder = MessagesDecoder::new(Quirks::anthropic());
    let frame = WireFrame::Text(message.to_string());
    let decoded = crate::driver::Reply::new(fold, decoder, Some(document::Message::default()))
        .decode([frame], "anthropic", Value::Null);
    let cost = match decoded.outcome {
        Ok(response) => response.usage.cost,
        Err(error) => panic!("the reply ends: {error}"),
    };
    let Some(cost) = cost else {
        panic!("the catalog prices Opus 5.5");
    };
    assert!((cost.total - 0.176192).abs() < 1e-9, "{cost:?}");
}

/// A request that names no model is priced, write lifetimes included, as
/// the model the reply names.
#[test]
fn a_reply_without_a_requested_model_is_priced_as_the_model_it_names() {
    let split = json!({"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 22_002});
    let message = json!({"type": "message", "id": "msg", "role": "assistant", "content": [],
        "model": CLAUDE_OPUS_5_5, "stop_reason": "end_turn", "usage": written(22_002, split)});
    let Some(cost) = cost_of(Quirks::anthropic(), "", &[message]) else {
        panic!("the catalog prices Opus 5.5");
    };
    assert!((cost.total - 0.176192).abs() < 1e-9, "{cost:?}");
}

/// A split in a `message_delta` before the last is priced, as the
/// reassembled reply holds it.
#[test]
fn a_split_from_an_earlier_message_delta_is_priced() {
    let frames = [
        json!({"type": "message_start", "message": {"id": "msg", "role": "assistant",
            "content": [], "model": CLAUDE_OPUS_5_5, "stop_reason": null,
            "usage": {"input_tokens": 4, "output_tokens": 0, "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 22_002}}}),
        json!({"type": "message_delta", "delta": {"stop_reason": null},
            "usage": {"cache_creation":
                {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 22_002}}}),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 8}}),
    ];
    let Some(cost) = cost_of(Quirks::anthropic(), CLAUDE_OPUS_5_5, &frames) else {
        panic!("the catalog prices Opus 5.5");
    };
    assert!(cost.is_complete(), "{cost:?}");
    assert!((cost.total - 0.176192).abs() < 1e-9, "{cost:?}");
}

/// A malformed split in the terminal `message_delta` replaces a valid one
/// from `message_start`, so the writes stay unpriced.
#[test]
fn a_malformed_terminal_split_leaves_the_writes_unpriced() {
    let split = json!({"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 100});
    let frames = [
        json!({"type": "message_start", "message": {"id": "msg", "role": "assistant",
            "content": [], "model": CLAUDE_OPUS_5_5, "stop_reason": null,
            "usage": written(100, split)}}),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 8, "cache_creation": "invalid"}}),
    ];
    let Some(cost) = cost_of(Quirks::anthropic(), CLAUDE_OPUS_5_5, &frames) else {
        panic!("the known parts still have prices");
    };
    assert_eq!(cost.cache_write, None);
    assert!(!cost.is_complete(), "{cost:?}");
}

/// Synthetic Messages usage: 4 uncached input and 8 output tokens, with
/// `written` cache writes split as `split` states.
fn written(written: u64, split: Value) -> Value {
    json!({"input_tokens": 4, "output_tokens": 8, "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": written, "cache_creation": split})
}

/// Each cache lifetime has its price. The one-hour sample matches the
/// sanitized acceptance capture.
#[test]
fn anthropic_prices_each_cache_lifetime() {
    for (short, long, expected) in [
        (22_002, 0, 0.110186),
        (0, 22_002, 0.176192),
        (11_001, 11_001, 0.143189),
        (0, 0, 0.000176),
    ] {
        let split = json!({"ephemeral_5m_input_tokens": short, "ephemeral_1h_input_tokens": long});
        let cost = priced(Quirks::anthropic(), written(short + long, split));
        let Some(cost) = cost else {
            panic!("the catalog prices Opus 5.5");
        };
        assert!(cost.is_complete(), "{cost:?}");
        assert!(
            (cost.total - expected).abs() < 1e-9,
            "{short}/{long}: {cost:?}"
        );
    }
}

/// A missing or contradictory split leaves the writes unpriced rather than
/// passing as a complete estimate. The malformed values are synthetic.
#[test]
fn anthropic_requires_a_complete_consistent_cache_split() {
    for split in [
        Value::Null,
        json!({}),
        json!({"ephemeral_5m_input_tokens": 100}),
        json!({"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": "100"}),
        json!({"ephemeral_5m_input_tokens": -1, "ephemeral_1h_input_tokens": 101}),
        json!({"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 99}),
        json!({"ephemeral_5m_input_tokens": u64::MAX, "ephemeral_1h_input_tokens": 101}),
    ] {
        let Some(cost) = priced(Quirks::anthropic(), written(100, split.clone())) else {
            panic!("the known parts still have prices");
        };
        assert_eq!(cost.cache_write, None, "{split}");
        assert!(!cost.is_complete(), "{split}");
        assert!((cost.total - 0.000176).abs() < 1e-9, "{split}: {cost:?}");
    }
}

/// A gateway's writes keep the catalog's one write price, whatever split
/// it reports.
#[test]
fn cache_lifetime_pricing_does_not_apply_to_gateways() {
    let split = json!({"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 100});
    let pricing = crate::catalog::Catalog::builtin()
        .get_vendor("anthropic", CLAUDE_OPUS_5_5)
        .and_then(|resolved| resolved.spec.pricing.as_ref());
    let usage = crate::completion::Usage::new()
        .input_tokens(104)
        .output_tokens(8)
        .cached_input_tokens(0)
        .cache_creation_input_tokens(100);
    assert_eq!(
        priced(Quirks::gateway(), written(100, split)),
        pricing.and_then(|pricing| pricing.cost(&usage))
    );
}

/// Long-context replies bill both uncached input and 5m / 1h cache writes at
/// the long-context tier's rates (1h writes at 2x the long-context input rate).
#[test]
fn anthropic_prices_long_context_cache_lifetimes_at_tier_rates() {
    let model = "claude-haiku-5-5";
    let usage = json!({
        "input_tokens": 50_000,
        "output_tokens": 10_000,
        "cache_read_input_tokens": 40_000,
        "cache_creation_input_tokens": 60_000,
        "cache_creation": {
            "ephemeral_5m_input_tokens": 20_000,
            "ephemeral_1h_input_tokens": 40_000
        }
    });
    // Total input = 50k + 40k + 60k = 150k > 100k threshold:
    // long-context rates: input=0.5, output=2.5, cache_read=0.05, cache_write=0.625, 1h=1.0
    let frames = vec![
        json!({"type": "message_start", "message": {
            "id": "msg_lc", "type": "message", "role": "assistant",
            "content": [], "model": model, "stop_reason": null,
            "usage": usage}}),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 10_000}}),
    ];
    let Some(cost) = cost_of(Quirks::anthropic(), model, &frames) else {
        panic!("claude-haiku-5-5 is priced");
    };
    assert!(cost.is_complete(), "{cost:?}");
    let expected_input = 50_000.0 * 0.5 / 1_000_000.0;
    let expected_output = 10_000.0 * 2.5 / 1_000_000.0;
    let expected_read = 40_000.0 * 0.05 / 1_000_000.0;
    let expected_write = (20_000.0 * 0.625 + 40_000.0 * 1.0) / 1_000_000.0;
    assert!((cost.input.unwrap_or(-1.0) - expected_input).abs() < 1e-12);
    assert!((cost.output.unwrap_or(-1.0) - expected_output).abs() < 1e-12);
    assert!((cost.cache_read.unwrap_or(-1.0) - expected_read).abs() < 1e-12);
    assert!((cost.cache_write.unwrap_or(-1.0) - expected_write).abs() < 1e-12);
    assert!(
        (cost.total - (expected_input + expected_output + expected_read + expected_write)).abs()
            < 1e-12
    );
}

/// A negative cache-write rate or sparse long-context bracket missing output
/// never invents negative charges or borrows base rates on Anthropic TTL pricing.
#[test]
fn anthropic_ttl_pricing_rejects_negative_write_rate_and_sparse_long_context() {
    let model = "claude-custom-ttl";
    let anthropic = crate::providers::registry::ProviderId::catalog("anthropic").expect("known");
    let usage = json!({
        "input_tokens": 50_000,
        "output_tokens": 10_000,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 60_000,
        "cache_creation": {
            "ephemeral_5m_input_tokens": 60_000,
            "ephemeral_1h_input_tokens": 0
        }
    });
    let frames = [
        json!({"type": "message_start", "message": {
            "id": "msg_bad", "type": "message", "role": "assistant",
            "content": [], "model": model, "stop_reason": null,
            "usage": usage}}),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 10_000}}),
    ];
    let decode_cost = |spec: crate::catalog::ModelSpec| -> Option<crate::completion::Cost> {
        let origin = crate::message::Origin::new(
            crate::providers::anthropic::wire::MESSAGES_API,
            "anthropic",
            model,
        );
        let fold = crate::operation::ReplyFold::new(origin)
            .with_facts(crate::catalog::ModelFacts::new(spec));
        let wire_frames = frames.iter().map(|json| WireFrame::Text(json.to_string()));
        let decoded = crate::driver::Reply::new(
            fold,
            MessagesDecoder::new(Quirks::anthropic()),
            Some(document::Message::default()),
        )
        .decode(wire_frames, "anthropic", Value::Null);
        match decoded.outcome {
            Ok(response) => response.usage.cost,
            Err(error) => panic!("the reply ends: {error}"),
        }
    };

    // Negative cache_write rate leaves cache_write unknown (incomplete), never negative.
    let neg_spec = crate::catalog::ModelSpec::new(anthropic, model)
        .with_pricing(crate::catalog::Pricing::new(1.0, 5.0).with_cache_write(-1.0));
    let neg_cost = decode_cost(neg_spec).expect("other parts still priced");
    assert_eq!(neg_cost.cache_write, None);
    assert!(!neg_cost.is_complete());

    // Sparse long-context bracket missing output returns None (does not inherit base output).
    let sparse_spec = crate::catalog::ModelSpec::new(anthropic, model).with_pricing(
        crate::catalog::Pricing::new(1.0, 5.0).with_long_context(crate::catalog::LongContext::new(
            100_000,
            crate::catalog::Rates {
                input: Some(2.0),
                output: None,
                ..crate::catalog::Rates::default()
            },
        )),
    );
    assert_eq!(decode_cost(sparse_spec), None);
}

/// Counts whose sum passes `u64::MAX` fail the reply, without a panic or a
/// wrapped total.
#[test]
fn usage_counts_that_overflow_fail_the_reply() {
    let mut frames = reply(Vec::new(), "end_turn");
    if let Some(start) = frames.first_mut() {
        start["message"]["usage"] = json!({
            "input_tokens": u64::MAX, "cache_read_input_tokens": 1, "output_tokens": 1
        });
    }
    let failed = streamed(&frames).map(|response| response.usage);
    assert!(
        failed
            .as_ref()
            .is_err_and(|error| error.to_string().contains("overflow")),
        "{failed:?}"
    );
}

/// Running output and thinking counts from an earlier `message_delta`
/// survive a terminal `message_delta` that omits `usage` or omits those
/// fields, while an explicit zero in the terminal delta is preserved.
#[test]
fn terminal_message_delta_keeps_running_output_and_thinking_counts() {
    let start = json!({
        "type": "message_start",
        "message": {
            "id": "msg_1", "type": "message", "role": "assistant", "model": CLAUDE_SONNET_4_6,
            "content": [], "stop_reason": null, "stop_sequence": null,
            "usage": {"input_tokens": 10, "output_tokens": 1}
        }
    });
    let running = json!({
        "type": "message_delta",
        "delta": {"stop_reason": null},
        "usage": {"output_tokens": 50, "output_tokens_details": {"thinking_tokens": 12}}
    });

    for terminal in [
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}}),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {}}),
    ] {
        let response =
            streamed(&[start.clone(), running.clone(), terminal]).expect("the reply decodes");
        assert_eq!(response.usage.input_tokens, Some(10));
        assert_eq!(response.usage.output_tokens, Some(50));
        assert_eq!(response.usage.reasoning_tokens, Some(12));
        assert_eq!(response.usage.total_tokens, Some(60));
        assert_eq!(response.raw["usage"]["output_tokens"], 50);
    }

    let explicit_zero = json!({
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn"},
        "usage": {"output_tokens": 0, "output_tokens_details": {"thinking_tokens": 0}}
    });
    let response = streamed(&[start, running, explicit_zero]).expect("the reply decodes");
    assert_eq!(response.usage.output_tokens, Some(0));
    assert_eq!(response.usage.reasoning_tokens, Some(0));
    assert_eq!(response.usage.total_tokens, Some(10));
}

/// Placeholder output and thinking counts in `message_start` are not promoted
/// to final usage when no `message_delta` reports output or thinking counts
/// (whether or not an intervening delta updates input tokens).
#[test]
fn message_start_output_placeholder_is_not_promoted_to_final_usage() {
    let start = json!({
        "type": "message_start",
        "message": {
            "id": "msg_1", "type": "message", "role": "assistant", "model": CLAUDE_SONNET_4_6,
            "content": [], "stop_reason": null, "stop_sequence": null,
            "usage": {
                "input_tokens": 10,
                "output_tokens": 1,
                "output_tokens_details": {"thinking_tokens": 2}
            }
        }
    });
    let terminal = json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}});
    let response = streamed(&[start.clone(), terminal.clone()]).expect("the reply decodes");
    assert_eq!(response.usage.input_tokens, Some(10));
    assert_eq!(response.usage.output_tokens, None);
    assert_eq!(response.usage.reasoning_tokens, None);
    assert_eq!(response.usage.total_tokens, None);

    let input_only = json!({
        "type": "message_delta",
        "delta": {"stop_reason": null},
        "usage": {"input_tokens": 15}
    });
    let response = streamed(&[start, input_only, terminal]).expect("the reply decodes");
    assert_eq!(response.usage.input_tokens, Some(15));
    assert_eq!(response.usage.output_tokens, None);
    assert_eq!(response.usage.reasoning_tokens, None);
    assert_eq!(response.usage.total_tokens, None);
}
