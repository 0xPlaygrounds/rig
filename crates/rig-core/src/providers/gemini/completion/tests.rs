use futures::StreamExt;
use serde_json::json;

use super::*;
use crate::completion::{FinishReason, Media, Place, ReplayTarget, ToolDefinition, Usage};
use crate::error::{ErrorKind, ErrorReport};
use crate::message::{
    AssistantContent, AssistantMessage, CallId, DocumentSourceKind, Image, ImageMediaType, Message,
    Origin, Reasoning, ToolCall, ToolFunction, ToolName, ToolResult, ToolResultContent,
    UserContent,
};
use crate::providers::gemini::GeminiConfig;
use crate::test_utils::history::{assert_every_variant, assert_restated_agrees, decode};
use crate::test_utils::{MockStreamingClient, RecordingHttpClient, TraceCapture};
use crate::wire::{Body, Mode, Operation, Wire, WireFrame};

const FLASH_25: &str = "gemini-2.5-flash";
const FLASH_3: &str = "gemini-3-flash-preview";

/// `crates/rig-cassette/fixtures/cassettes/gemini/thought_text_matrix/blocking_keeps_a_trailing_thought_signature.yaml`
const SIGNED_UNARY: &str = r#"{"candidates":[{"content":{"parts":[{"text":"289","thoughtSignature":"c2lnbmF0dXJl"}],"role":"model"},"finishReason":"STOP","index":0}],"modelVersion":"gemini-3-flash-preview","responseId":"id_REDACTED_1","usageMetadata":{"candidatesTokenCount":2,"promptTokenCount":14,"promptTokensDetails":[{"modality":"TEXT","tokenCount":14}],"serviceTier":"standard","thoughtsTokenCount":43,"totalTokenCount":59}}"#;

/// `crates/rig-cassette/fixtures/cassettes/gemini/thought_text_matrix/streaming_twin_agrees_on_a_trailing_thought_signature.yaml`
const SIGNED_STREAM: &str = concat!(
    r#"data: {"candidates":[{"content":{"parts":[{"text":"289"}],"role":"model"},"index":0}],"modelVersion":"gemini-3-flash-preview","responseId":"id_REDACTED_1","usageMetadata":{"candidatesTokenCount":3,"promptTokenCount":14,"promptTokensDetails":[{"modality":"TEXT","tokenCount":14}],"serviceTier":"standard","thoughtsTokenCount":43,"totalTokenCount":60}}"#,
    "\r\n\r\n",
    r#"data: {"candidates":[{"content":{"parts":[{"text":"","thoughtSignature":"c2lnbmF0dXJl"}],"role":"model"},"finishReason":"STOP","index":0}],"modelVersion":"gemini-3-flash-preview","responseId":"id_REDACTED_1","usageMetadata":{"candidatesTokenCount":3,"promptTokenCount":14,"promptTokensDetails":[{"modality":"TEXT","tokenCount":14}],"serviceTier":"standard","thoughtsTokenCount":43,"totalTokenCount":60}}"#,
    "\r\n\r\n",
);

fn wire(model: &str) -> GenerateContent {
    GenerateContent::new(GeminiConfig::new("test-key"), model)
}

fn contents_for(history: Vec<Message>, model: &str) -> Result<Vec<Value>, EncodeError> {
    contents(&history, &wire(model), model)
}

fn to_content_for(model: &str, message: impl Into<Message>) -> Result<Value, EncodeError> {
    contents_for(vec![message.into()], model)?
        .into_iter()
        .next()
        .ok_or_else(|| EncodeError::request("no content"))
}

fn to_content(message: impl Into<Message>) -> Result<Value, EncodeError> {
    to_content_for(FLASH_25, message)
}

fn body_for(request: CompletionRequest, model: &str) -> Map<String, Value> {
    request_body(&request, &wire(model), model, None, |_| {})
        .and_then(|body| Ok(body.deserialize()?))
        .expect("the request encodes")
}

fn prepared_body(model: &str, request: CompletionRequest) -> Value {
    let w = wire(model);
    let request = crate::operation::Completion::prepare(request, &w.describe()).expect("prepares");
    let encoded = w.encode(request, Mode::Unary).expect("encodes");
    let Body::Bytes(bytes) = encoded.request.body() else {
        panic!("a JSON body");
    };
    serde_json::from_slice(bytes).expect("JSON")
}

fn parts(content: &Value) -> &[Value] {
    content["parts"].as_array().map_or(&[], Vec::as_slice)
}

fn tool_result_response_for(
    model: &str,
    call: CallId,
    name: &str,
    content: Vec<ToolResultContent>,
) -> Value {
    let msg = Message::User {
        content: vec![UserContent::ToolResult(ToolResult {
            is_error: false,
            call,
            name: ToolName::new(name).expect("tool name"),
            content,
        })],
    };
    let encoded = to_content_for(model, msg).expect("tool result should convert");
    assert_eq!(encoded["role"], "user");
    let [part] = parts(&encoded) else {
        panic!("one tool result part: {encoded}");
    };
    part.get("functionResponse")
        .unwrap_or_else(|| panic!("expected functionResponse: {encoded}"))
        .clone()
}

fn tool_result_response(name: &str, content: Vec<ToolResultContent>) -> Value {
    tool_result_response_for(FLASH_25, CallId::from_wire(""), name, content)
}

fn signed_text(text: &str, sig: &str) -> AssistantContent {
    AssistantContent::text(text).with_native(json!({ "text": text, "thoughtSignature": sig }))
}

async fn fold_unary(
    model: &str,
    body: impl Into<bytes::Bytes>,
) -> Result<crate::completion::CompletionResponse, ProviderError> {
    crate::driver::Model::new(wire(model), RecordingHttpClient::new(body))
        .call(CompletionRequest::new("probe"))
        .await
}

async fn unary(model: &str, body: &'static str) -> crate::completion::CompletionResponse {
    fold_unary(model, body)
        .await
        .expect("the recorded unary reply decodes")
}

async fn streamed(model: &str, body: &'static str) -> crate::completion::CompletionResponse {
    let mut stream = crate::driver::Model::new(
        wire(model),
        MockStreamingClient {
            sse_bytes: bytes::Bytes::from_static(body.as_bytes()),
        },
    )
    .stream(CompletionRequest::new("probe"))
    .expect("the stream opens");
    while let Some(item) = stream.next().await {
        item.expect("the recorded stream carries no in-band error");
    }
    stream
        .finish()
        .await
        .expect("the stream produced a terminal record")
}

#[tokio::test]
async fn blocked_prompts_report_verdict_ratings_and_retryability() {
    for (reason, retryable) in [
        ("SAFETY", false),
        ("BLOCKLIST", false),
        ("PROHIBITED_CONTENT", false),
        ("OTHER", true),
        ("SOMETHING_NEW", true),
    ] {
        let error = fold_unary(
            FLASH_25,
            json!({"promptFeedback": {"blockReason": reason}}).to_string(),
        )
        .await
        .expect_err("blocked");
        assert_eq!(error.is_retryable(), retryable, "{reason}: {error:?}");
        let report = ErrorReport::from(&error);
        assert_eq!(
            (report.retryable, report.refusal, report.kind),
            (retryable, !retryable, ErrorKind::ProviderResponse),
            "{reason}: {report:?}"
        );
        assert_eq!(report.code.as_deref(), Some(reason), "{reason}");
        assert!(
            !report.message.contains(reason)
                && report
                    .provider_response_body()
                    .is_some_and(|body| body.contains(&format!("block_reason={reason}"))),
            "{reason}: {}",
            report.message
        );
        assert!(
            matches!(&error, ProviderError::ProviderResponse(r)
                if r.status == Some(http::StatusCode::OK)
                && r.body.contains("blocked the prompt")
                && r.body.contains(reason)
                && r.refusal == !retryable
                && r.code.as_deref() == Some(reason)),
            "{reason}: {error:?}"
        );
    }

    // Safety ratings reach the diagnostic, not Display.
    let rated = fold_unary(
        FLASH_25,
        json!({
            "promptFeedback": {
                "blockReason": "PROHIBITED_CONTENT",
                "safetyRatings": [{"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "probability": "HIGH"}]
            },
            "usageMetadata": {"promptTokenCount": 12, "totalTokenCount": 12}
        })
        .to_string(),
    )
    .await
    .expect_err("blocked");
    assert!(!rated.to_string().contains("PROHIBITED_CONTENT"));
    let rated = rated.provider_response_body().expect("diagnostic");
    assert!(
        rated.contains("PROHIBITED_CONTENT")
            && rated.contains("HARM_CATEGORY_DANGEROUS_CONTENT")
            && rated.contains("HIGH"),
        "{rated}"
    );

    // Unspecified block reason with no candidates is truncated, not a block.
    let unspec = fold_unary(
        FLASH_25,
        json!({"promptFeedback": {"blockReason": "BLOCK_REASON_UNSPECIFIED"}}).to_string(),
    )
    .await
    .expect_err("no candidates");
    assert!(matches!(unspec, ProviderError::Truncated), "{unspec}");

    // Unknown block reason preserves its wire spelling directly through blocked_prompt_error.
    let future = blocked_prompt_error(&json!({ "blockReason": "BLOCK_REASON_FUTURE" }))
        .expect("an unknown block reason is a block");
    assert!(
        matches!(&future, ProviderError::ProviderResponse(r) if r.code.as_deref() == Some("BLOCK_REASON_FUTURE")),
        "{future:?}"
    );
}

#[test]
fn test_unknown_finish_reason_round_trips_verbatim() {
    assert_eq!(
        map_google_finish_reason("FINISH_REASON_FUTURE"),
        FinishReason::Other("FINISH_REASON_FUTURE".to_string())
    );
}

#[tokio::test]
async fn test_streaming_candidate_with_unknown_finish_reason_stays_parseable() {
    let converted = streamed(
        FLASH_25,
        concat!(
            r#"data: {"candidates":[{"content":{"parts":[{"text":"done"}],"role":"model"},"finishReason":"FINISH_REASON_FUTURE"}]}"#,
            "\r\n\r\n",
        ),
    )
    .await;
    assert_eq!(converted.text(), "done");
    assert_eq!(
        converted.finish_reason(),
        Some(FinishReason::Other("FINISH_REASON_FUTURE".to_string()))
    );
}

#[tokio::test]
async fn test_completion_response_carries_normalized_metadata() {
    let converted = unary(
        FLASH_25,
        r#"{"responseId":"resp-meta","modelVersion":"gemini-2.0-flash-001","candidates":[{"content":{"parts":[{"text":"hi"}],"role":"model"},"finishReason":"MAX_TOKENS"}]}"#,
    )
    .await;
    assert_eq!(converted.provider(), PROVIDER_NAME);
    assert_eq!(converted.model(), Some("gemini-2.0-flash-001"));
    assert_eq!(converted.response_id(), Some("resp-meta"));
    assert_eq!(converted.finish_reason(), Some(FinishReason::Length));
}

#[test]
fn test_tool_result_with_image_content() {
    let response = tool_result_response_for(
        FLASH_3,
        CallId::from_wire("call-123"),
        "test_tool",
        vec![
            ToolResultContent::text(r#"{"status": "success"}"#),
            ToolResultContent::image_base64(
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",
                Some(ImageMediaType::PNG),
                None,
            ),
        ],
    );
    assert_eq!(response["name"], "test_tool");
    assert_eq!(response["id"], "call-123");
    assert_eq!(
        response["response"],
        json!({ "result": r#"{"status": "success"}"# })
    );
    let inline = response
        .pointer("/parts/0/inlineData")
        .expect("inline image data");
    assert_eq!(inline["mimeType"], "image/png");
    assert!(inline["data"].as_str().is_some_and(|d| !d.is_empty()));
    assert!(inline.get("displayName").is_none());
}

#[test]
fn mixed_inline_images_and_text_keep_text_response_and_ordered_parts() {
    let response = tool_result_response(
        "ordered_tool",
        vec![
            ToolResultContent::image_base64("first-image", Some(ImageMediaType::PNG), None),
            ToolResultContent::text("between-images"),
            ToolResultContent::image_base64("second-image", Some(ImageMediaType::JPEG), None),
        ],
    );
    assert_eq!(response["response"], json!({ "result": "between-images" }));
    assert_eq!(
        response["parts"],
        json!([
            { "inlineData": { "mimeType": "image/png", "data": "first-image" } },
            { "inlineData": { "mimeType": "image/jpeg", "data": "second-image" } },
        ])
    );
}

#[test]
fn mixed_inline_image_and_json_keep_structured_value_and_media_part() {
    let response = tool_result_response(
        "ordered_tool",
        vec![
            ToolResultContent::json(json!({ "status": "ok" })),
            ToolResultContent::image_base64("image-data", Some(ImageMediaType::PNG), None),
        ],
    );
    assert_eq!(
        response["response"],
        json!({ "result": { "status": "ok" } })
    );
    assert_eq!(
        response.pointer("/parts/0/inlineData/data"),
        Some(&json!("image-data"))
    );
    assert!(
        response
            .pointer("/parts/0/inlineData/displayName")
            .is_none()
    );
}

#[test]
fn tool_results_carry_only_jpeg_png_and_webp() {
    let image = |media_type| Image {
        data: DocumentSourceKind::base64("aW1hZ2U="),
        media_type: Some(media_type),
        ..Image::default()
    };
    for mt in [
        ImageMediaType::JPEG,
        ImageMediaType::PNG,
        ImageMediaType::WEBP,
    ] {
        assert!(super::encodes(
            Media::Image(&image(mt), Place::ToolResult),
            false
        ));
    }
    for mt in [
        ImageMediaType::GIF,
        ImageMediaType::HEIC,
        ImageMediaType::HEIF,
        ImageMediaType::SVG,
    ] {
        assert!(
            !super::encodes(Media::Image(&image(mt.clone()), Place::ToolResult), false),
            "{mt:?}"
        );
    }
    assert!(super::encodes(
        Media::Image(&image(ImageMediaType::HEIC), Place::User),
        false
    ));
}

#[test]
fn structured_json_refs_remain_literal_with_unreferenced_image_parts() {
    let response = tool_result_response(
        "collision_tool",
        vec![
            ToolResultContent::json(json!({ "literal": { "$ref": "tool_result_image_0" } })),
            ToolResultContent::image_base64("image-data", Some(ImageMediaType::PNG), None),
        ],
    );
    assert_eq!(
        response["response"],
        json!({ "result": { "literal": { "$ref": "tool_result_image_0" } } })
    );
    assert!(
        response
            .pointer("/parts/0/inlineData/displayName")
            .is_none(),
        "{response}"
    );
}

#[test]
fn tool_result_literal_text_and_structured_json_remain_distinct() {
    for (tool_content, expected) in [
        (
            ToolResultContent::text(r#"{"status":"ok"}"#),
            json!({ "result": "{\"status\":\"ok\"}" }),
        ),
        (
            ToolResultContent::json(json!({ "status": "ok" })),
            json!({ "result": { "status": "ok" } }),
        ),
    ] {
        let response = tool_result_response("test_tool", vec![tool_content]);
        assert_eq!(response["response"], expected);
    }
}

#[test]
fn echoed_minted_handle_never_reaches_the_function_response_id() {
    let call = ToolCall::new(
        CallId::from_wire(""),
        ToolFunction::new(ToolName::new("lookup").expect("tool name"), json!({})),
    );
    let response = tool_result_response_for(
        FLASH_25,
        call.id.clone(),
        call.function.name.as_str(),
        vec![ToolResultContent::text("out")],
    );
    assert!(response.get("id").is_none(), "{response}");
}

#[test]
fn a_url_tool_result_image_is_sent_as_file_data() {
    let response = tool_result_response_for(
        FLASH_3,
        CallId::from_wire(""),
        "screenshot_tool",
        vec![
            ToolResultContent::Image(Image {
                data: DocumentSourceKind::Url("https://example.com/image.png".to_string()),
                media_type: Some(ImageMediaType::PNG),
                detail: None,
                native: None,
            }),
            ToolResultContent::text("after-image"),
        ],
    );
    assert_eq!(response["response"], json!({"result": "after-image"}));
    assert_eq!(
        response.pointer("/parts/0/fileData"),
        Some(&json!({ "fileUri": "https://example.com/image.png", "mimeType": "image/png" }))
    );
}

#[tokio::test]
async fn a_trailing_thought_signature_joins_the_text_it_follows() {
    let buffered = unary(FLASH_3, SIGNED_UNARY).await;
    let stream = streamed(FLASH_3, SIGNED_STREAM).await;
    assert_eq!(buffered.message(), stream.message());
    let signed = json!({ "text": "289", "thoughtSignature": "c2lnbmF0dXJl" });
    let [AssistantContent::Text(text)] = buffered.choice.as_slice() else {
        panic!("one answer text: {:?}", buffered.choice);
    };
    assert_eq!(text.text, "289");
    assert_eq!(text.native.as_ref().map(|n| &n.item), Some(&signed));
    let replayed = to_content(buffered.choice.clone()).expect("the turn replays");
    assert_eq!(replayed["parts"], json!([signed]));
}

#[tokio::test]
async fn unary_and_streamed_twins_report_one_genai_operation() {
    let _isolation = crate::test_utils::scoped_tracing_subscriber_guard().await;
    let capture = TraceCapture::default();
    let _default = tracing::subscriber::set_default(capture.subscriber());
    unary(FLASH_3, SIGNED_UNARY).await;
    streamed(FLASH_3, SIGNED_STREAM).await;
    tracing::callsite::rebuild_interest_cache();
    capture.clear();

    unary(FLASH_3, SIGNED_UNARY).await;
    streamed(FLASH_3, SIGNED_STREAM).await;

    let spans: Vec<_> = capture
        .spans()
        .into_iter()
        .filter(|span| span.target == "rig::completions")
        .map(|s| {
            (
                s.name,
                s.value("gen_ai.operation.name").cloned(),
                s.value("gen_ai.request.stream").cloned(),
            )
        })
        .collect();
    assert_eq!(
        spans,
        [
            (
                "generate_content",
                Some(json!("generate_content")),
                Some(json!(false))
            ),
            (
                "generate_content",
                Some(json!("generate_content")),
                Some(json!(true))
            ),
        ]
    );
}

#[tokio::test]
async fn a_long_stream_records_its_response_metadata_once() {
    let chunk = r#"data: {"candidates":[{"content":{"parts":[{"text":"word "}],"role":"model"},"index":0}],"modelVersion":"gemini-3-flash-preview","responseId":"id_REDACTED_1","usageMetadata":{"candidatesTokenCount":3,"promptTokenCount":14,"totalTokenCount":17}}"#;
    let last = r#"data: {"candidates":[{"content":{"parts":[{"text":"end"}],"role":"model"},"finishReason":"STOP","index":0}],"modelVersion":"gemini-3-flash-preview","responseId":"id_REDACTED_1","usageMetadata":{"candidatesTokenCount":65,"promptTokenCount":14,"totalTokenCount":79}}"#;
    let body: &'static str =
        format!("{}{last}\r\n\r\n", format!("{chunk}\r\n\r\n").repeat(64)).leak();

    let _isolation = crate::test_utils::scoped_tracing_subscriber_guard().await;
    let capture = TraceCapture::default();
    let _default = tracing::subscriber::set_default(capture.subscriber());
    streamed(FLASH_3, SIGNED_STREAM).await;
    tracing::callsite::rebuild_interest_cache();
    capture.clear();

    let response = streamed(FLASH_3, body).await;
    assert_eq!(response.usage.output_tokens, Some(65));

    let spans = capture.spans();
    let matching: Vec<_> = spans
        .iter()
        .filter(|s| s.target == "rig::completions")
        .collect();
    let [span] = matching.as_slice() else {
        panic!("one completion span: {spans:?}");
    };
    assert_eq!(span.record_count("gen_ai.response.id"), 2);
    assert_eq!(span.record_count("gen_ai.response.model"), 2);
    assert_eq!(
        span.text("gen_ai.response.id").as_deref(),
        Some("id_REDACTED_1")
    );
    assert_eq!(span.u64("gen_ai.usage.output_tokens"), Some(65));
}

#[test]
fn a_text_signature_reaches_no_other_model() {
    let signed = AssistantMessage {
        origin: Some(Origin::new(
            "gemini.generate_content",
            PROVIDER_NAME,
            FLASH_3,
        )),
        ..AssistantMessage::new(vec![signed_text("the answer", "c2lnbmVk")])
    };
    let history = vec![Message::user("q"), signed.into()];
    for (model, part) in [
        (
            FLASH_3,
            json!({ "text": "the answer", "thoughtSignature": "c2lnbmVk" }),
        ),
        (FLASH_25, json!({ "text": "the answer" })),
    ] {
        let adapted = crate::completion::adapt(&history, &wire(model));
        let contents = contents_for(adapted, model).expect("the history encodes");
        assert_eq!(
            contents.get(1).map(|c| &c["parts"]),
            Some(&json!([part])),
            "{model}"
        );
    }
}

#[test]
fn a_signed_answer_text_round_trips_through_serde() {
    let message = Message::from(vec![signed_text("the answer", "c2lnbmVk")]);
    let loaded: Message =
        serde_json::from_str(&serde_json::to_string(&message).expect("ser")).expect("de");
    assert_eq!(loaded, message);
    let content = to_content(loaded).expect("the turn replays");
    let [part] = parts(&content) else {
        panic!("one answer part: {content}");
    };
    assert_eq!(part["thoughtSignature"], "c2lnbmVk");
    assert_ne!(part.get("thought"), Some(&json!(true)));
}

#[test]
fn canonical_blocks_rebuild_as_pi_rebuilds_them() {
    let message = Message::from(vec![
        AssistantContent::reasoning("why"),
        AssistantContent::Reasoning(Reasoning {
            redacted: true,
            ..Reasoning::default()
        }),
        AssistantContent::text("answer"),
        AssistantContent::tool_call(
            "call-1",
            ToolName::new("lookup").expect("tool name"),
            json!({ "q": 1 }),
        ),
    ]);
    for (model, call) in [
        (
            FLASH_25,
            json!({ "functionCall": { "name": "lookup", "args": { "q": 1 } } }),
        ),
        (
            FLASH_3,
            json!({
                "functionCall": { "name": "lookup", "args": { "q": 1 }, "id": "call-1" },
                "thoughtSignature": "skip_thought_signature_validator",
            }),
        ),
    ] {
        let contents = contents_for(vec![message.clone()], model).expect("the turn encodes");
        assert_eq!(
            contents.first().map(|c| &c["parts"]),
            Some(&json!([{ "thought": true, "text": "why" }, { "text": "answer" }, call])),
            "{model}"
        );
    }
}

#[test]
fn a_signature_that_is_not_base64_is_left_out() {
    let message = Message::from(vec![
        AssistantContent::text("a")
            .with_native(json!({ "text": "a", "thoughtSignature": "not base64!", "extra": 1 })),
        signed_text("b", "c2ln"),
    ]);
    let contents = contents_for(vec![message], FLASH_25).expect("the turn encodes");
    assert_eq!(
        contents.first().map(|c| &c["parts"]),
        Some(&json!([{ "text": "a", "extra": 1 }, { "text": "b", "thoughtSignature": "c2ln" }]))
    );
}

#[test]
fn call_ids_follow_the_models_that_take_them() {
    for (model, takes) in [
        (FLASH_25, false),
        ("gemini-2.0-flash", false),
        (FLASH_3, true),
        ("gemini-3.8-flash", true),
        ("gemini-live-3-flash", true),
        ("claude-sonnet-4-5", true),
        ("gpt-oss-120b", true),
        ("gemma-3-27b-it", false),
    ] {
        assert_eq!(requires_tool_call_id(model), takes, "{model}");
    }
    let foreign = format!("call.{}|x", "y".repeat(80));
    let normalized = normalize_tool_call_id(FLASH_3, &foreign);
    assert_eq!(normalized.len(), 64);
    assert!(normalized.starts_with("call_yyy"));
    assert_eq!(normalize_tool_call_id(FLASH_25, &foreign), foreign);
}

#[test]
fn current_turn_replay_drops_only_finished_signatures() {
    let mut body = body_for(
        CompletionRequest::from(vec![
            Message::user("one"),
            Message::from(vec![signed_text("first", "c2ln")]),
            Message::user("two"),
            Message::from(vec![signed_text("second", "c2ln")]),
        ]),
        FLASH_25,
    );
    let Some(Value::Array(contents)) = body.get_mut("contents") else {
        panic!("contents");
    };
    drop_finished_signatures(contents);
    assert_eq!(
        contents.get(1).map(|c| &c["parts"]),
        Some(&json!([{ "text": "first" }]))
    );
    assert_eq!(
        contents.get(3).map(|c| &c["parts"]),
        Some(&json!([{ "text": "second", "thoughtSignature": "c2ln" }]))
    );
}

#[test]
fn every_part_kind_survives_decode_and_replay() {
    let parts = vec![
        json!({ "thought": true, "text": "why", "thoughtSignature": "c2ln" }),
        json!({ "text": "plain", "futureField": 1 }),
        json!({ "functionCall": { "name": "lookup", "args": { "q": 1 }, "id": "c1", "futureField": true }, "thoughtSignature": "c2ln" }),
        json!({ "inlineData": { "mimeType": "image/png", "data": "iVBORw0KGgo=" } }),
        json!({ "functionResponse": { "name": "lookup", "response": { "ok": true } } }),
        json!({ "fileData": { "mimeType": "application/pdf", "fileUri": "gs://bucket/a.pdf" } }),
        json!({ "executableCode": { "language": "PYTHON", "code": "print(1)" } }),
        json!({ "codeExecutionResult": { "outcome": "OUTCOME_OK", "output": "1" } }),
        json!({ "futureKind": { "x": 1 } }),
    ];
    const KINDS: [&str; 7] = [
        "text",
        "inlineData",
        "functionCall",
        "functionResponse",
        "fileData",
        "executableCode",
        "codeExecutionResult",
    ];
    let known: Vec<usize> = parts
        .iter()
        .take(8)
        .map(|part| {
            KINDS
                .iter()
                .position(|k| part.get(*k).is_some())
                .expect("a known part")
        })
        .collect();
    assert_every_variant(&known, |kind| *kind, KINDS.len());

    let end = json!({ "finishReason": "STOP", "index": 0 });
    let document = |parts: &[Value], end: Option<&Value>| {
        let mut candidate = json!({ "content": { "parts": parts, "role": "model" } });
        if let (Some(candidate), Some(Value::Object(end))) = (candidate.as_object_mut(), end) {
            candidate.extend(end.clone());
        }
        WireFrame::Text(json!({ "candidates": [candidate], "responseId": "r" }).to_string())
    };
    let whole = vec![document(&parts, Some(&end))];
    let mut streamed: Vec<WireFrame> = parts
        .iter()
        .map(|p| document(std::slice::from_ref(p), None))
        .collect();
    streamed.push(document(&[], Some(&end)));

    let w = wire(FLASH_3);
    assert_restated_agrees(&w, whole.clone(), streamed.clone());
    for (mode, frames) in [(Mode::Unary, whole), (Mode::Streaming, streamed)] {
        let response = decode(&w, mode, frames).expect("the reply decodes");
        assert_eq!(response.choice.len(), parts.len(), "{mode:?}");
        let history = crate::completion::adapt(&[response.message().expect("a turn")], &w);
        let replayed = contents_for(history, FLASH_3).expect("the turn replays");
        assert_eq!(
            replayed.first().map(|c| &c["parts"]),
            Some(&json!(parts)),
            "{mode:?}"
        );
    }
}

#[test]
fn candidate_metadata_reaches_streamed_raw() {
    let metadata = json!({
        "finishReason": "STOP",
        "index": 0,
        "safetyRatings": [{ "category": "HARM_CATEGORY_HARASSMENT", "probability": "NEGLIGIBLE" }],
        "citationMetadata": { "citationSources": [{ "uri": "https://example.com", "startIndex": 0, "endIndex": 4 }] },
        "groundingMetadata": { "webSearchQueries": ["rig"], "groundingChunks": [{ "web": { "uri": "https://example.com" } }] },
        "urlContextMetadata": { "urlMetadata": [{ "retrievedUrl": "https://example.com" }] },
    });
    let first = json!({ "candidates": [{ "content": { "parts": [{ "text": "r" }], "role": "model" }, "index": 0 }] });
    let mut last = metadata.clone();
    last["content"] = json!({ "parts": [{ "text": "ig" }], "role": "model" });
    let frames = [first, json!({ "candidates": [last] })].map(|c| WireFrame::Text(c.to_string()));
    let response = decode(&wire(FLASH_25), Mode::Streaming, frames).expect("the reply decodes");
    let mut expected = metadata;
    expected["content"] = json!({ "parts": [{ "text": "rig" }], "role": "model" });
    assert_eq!(response.raw, json!({ "candidates": [expected] }));
}

#[test]
fn a_rig_issued_call_id_is_spelled_as_a_request_local_alias() {
    let call = ToolCall::from_wire(
        "",
        ToolFunction::new(ToolName::new("lookup").expect("tool name"), json!({})),
    );
    let history = vec![
        Message::from(call.clone()),
        Message::tool_results(vec![call.result(vec![ToolResultContent::text("out")])]),
    ];
    let contents = contents_for(history, FLASH_3).expect("the history encodes");
    assert_eq!(
        contents
            .first()
            .and_then(|c| c.pointer("/parts/0/functionCall/id")),
        Some(&json!("tool-0"))
    );
    assert_eq!(
        contents
            .get(1)
            .and_then(|c| c.pointer("/parts/0/functionResponse/id")),
        Some(&json!("tool-0"))
    );
}

#[test]
fn a_request_model_override_decides_call_id_normalization() {
    let w = wire(FLASH_25);
    assert_eq!(w.normalize_tool_call_id("a.b", FLASH_25, None), "a.b");
    assert_eq!(
        w.normalize_tool_call_id("a.b", "gemini-3-pro-preview", None),
        "a_b"
    );
}

#[tokio::test]
async fn an_unknown_traffic_type_or_modality_never_fails_the_reply() {
    let response = fold_unary(
        FLASH_25,
        r#"{"candidates":[{"content":{"parts":[{"text":"kept"}],"role":"model"},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":3,"candidatesTokenCount":2,"totalTokenCount":5,"trafficType":"ON_DEMAND_PRIORITY","promptTokensDetails":[{"modality":"HOLOGRAM","tokenCount":3}],"serviceTier":"flex"}}"#,
    )
    .await
    .expect("a usage label never fails the reply");
    assert_eq!(response.text(), "kept");
    assert_eq!(response.usage.total_tokens, Some(5));
}

#[test]
fn tool_result_images_reach_gemini_2_in_a_following_user_message() {
    let call = ToolCall::new(
        CallId::from_wire("call_shot"),
        ToolFunction::new(ToolName::new("shot").expect("name"), json!({})),
    );
    let image = Image {
        data: DocumentSourceKind::base64("aW1hZ2U="),
        media_type: Some(ImageMediaType::PNG),
        ..Image::default()
    };
    let history = vec![
        Message::user("look"),
        Message::Assistant(AssistantMessage::new(vec![AssistantContent::ToolCall(
            call.clone(),
        )])),
        Message::User {
            content: vec![UserContent::ToolResult(call.result(vec![
                ToolResultContent::text("see"),
                ToolResultContent::Image(image),
            ]))],
        },
    ];
    let request = |history: Vec<Message>| {
        let mut req = CompletionRequest::new("next").tools(vec![ToolDefinition {
            name: ToolName::new("shot").expect("a tool name"),
            description: "Take a screenshot".to_owned(),
            parameters: json!({ "type": "object", "properties": {} }),
            annotations: Default::default(),
            strict: None,
            provenance: None,
        }]);
        req.chat_history = history.into_iter().map(Into::into).collect();
        req
    };
    let find_response = |body: &Value| {
        body["contents"]
            .as_array()
            .into_iter()
            .flatten()
            .flat_map(|c| c["parts"].as_array().into_iter().flatten())
            .find_map(|p| p.get("functionResponse"))
            .expect("the result is sent")
            .clone()
    };

    let body2 = prepared_body(FLASH_25, request(history.clone()));
    assert!(find_response(&body2).get("parts").is_none());
    assert!(
        body2["contents"]
            .as_array()
            .expect("contents")
            .iter()
            .any(|c| {
                c["role"] == "user" && parts(c).iter().any(|p| p.get("inlineData").is_some())
            }),
        "the image follows in a user message: {body2}"
    );
    let body3 = prepared_body(FLASH_3, request(history));
    assert!(find_response(&body3).get("parts").is_some());
}

#[test]
fn a_turn_with_nothing_to_send_is_no_content() {
    let turn = AssistantMessage::new(vec![AssistantContent::reasoning("")]);
    let contents = contents_for(
        vec![
            Message::user("q"),
            Message::Assistant(turn),
            Message::user("next"),
        ],
        FLASH_3,
    )
    .expect("encodes");
    assert!(
        contents.iter().all(|c| !parts(c).is_empty()),
        "{contents:?}"
    );
}

#[test]
fn a_later_system_message_folds_into_the_instruction() {
    let history = vec![
        Message::system("s0"),
        Message::user("a"),
        Message::Assistant(AssistantMessage::new(vec![AssistantContent::text("ok")])),
        Message::user("b"),
        Message::system("later"),
        Message::user("c"),
    ];
    let body = prepared_body(FLASH_25, CompletionRequest::from(history));
    let roles: Vec<&str> = body["contents"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|c| c["role"].as_str())
        .collect();
    assert_eq!(roles, ["user", "model", "user"], "{}", body["contents"]);
    let instruction = body["systemInstruction"].to_string();
    assert!(
        instruction.contains("s0") && instruction.contains("later"),
        "{instruction}"
    );
}

#[test]
fn an_omitted_usage_count_is_zero() {
    let usage = usage_of(&json!({"promptTokenCount": 10}));
    assert_eq!(
        (usage.input_tokens, usage.output_tokens, usage.total_tokens),
        (Some(10), Some(0), Some(10))
    );
}

#[test]
fn a_malformed_usage_count_is_unreported() {
    for malformed in [
        json!("invalid"),
        json!(null),
        json!(-1),
        json!(1.5),
        json!({}),
    ] {
        let usage = usage_of(&json!({"promptTokenCount": malformed, "candidatesTokenCount": 7}));
        assert_eq!(
            (usage.input_tokens, usage.output_tokens, usage.total_tokens),
            (None, Some(7), None),
            "{malformed}"
        );
    }
    for container in [json!(null), json!("invalid"), json!([]), json!(42)] {
        assert_eq!(usage_of(&container), Usage::default(), "{container}");
    }
    let empty_obj = usage_of(&json!({}));
    assert_eq!(
        (
            empty_obj.input_tokens,
            empty_obj.output_tokens,
            empty_obj.total_tokens
        ),
        (Some(0), Some(0), Some(0))
    );
}
