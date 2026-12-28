use serde_json::{Value, json};

use super::*;
use crate::completion::{CompletionRequest, CompletionResponse, FinishReason, ToolDefinition};
use crate::error::{ErrorKind, ErrorReport};
use crate::message::{
    AssistantContent, Message, Source, SourceLocation, ToolResultContent, UserContent,
};
use crate::providers::gemini::{GeminiConfig, completion::GenerateContent};
use crate::test_utils::history::decode;
use crate::wire::{Mode, Operation, Wire};

const FLASH_25: &str = "gemini-2.5-flash";
const FLASH_3: &str = "gemini-3-flash-preview";

pub(super) fn wire(model: &str) -> GenerateContent {
    GenerateContent::new(GeminiConfig::new("test-key"), model)
}

pub(super) fn frame(value: Value) -> WireFrame {
    WireFrame::Text(value.to_string())
}

pub(super) fn model_chunk(parts: Value, finish: Option<&str>, extra: Value) -> Value {
    let mut candidate = json!({"content": {"role": "model", "parts": parts}});
    if let Some(reason) = finish {
        candidate["finishReason"] = json!(reason);
    }
    if let (Some(map), Value::Object(extra)) = (candidate.as_object_mut(), extra) {
        map.extend(extra);
    }
    json!({"candidates": [candidate]})
}

fn model_reply(parts: Value) -> Value {
    model_chunk(parts, Some("STOP"), json!({}))
}

fn decoded(reply: Value) -> Result<CompletionResponse, ProviderError> {
    decode(&wire(FLASH_25), Mode::Unary, [frame(reply)])
}

pub(super) fn replayed(model: &str, response: &CompletionResponse) -> Value {
    let w = wire(model);
    let mut history = vec![Message::user("q"), response.message().expect("a turn")];
    let calls: Vec<_> = response.tool_calls().cloned().collect();
    if calls.is_empty() {
        history.push(Message::user("n"));
    } else {
        history.push(Message::User {
            content: calls
                .iter()
                .map(|c| UserContent::ToolResult(c.result(vec![ToolResultContent::text("ok")])))
                .collect(),
        });
    }
    let mut request = CompletionRequest::from(history);
    request.tools = calls
        .iter()
        .map(|call| {
            ToolDefinition {
                name: call.function.name.clone(),
                description: "a tool".to_owned(),
                parameters: json!({"type": "object"}),
                annotations: Default::default(),
                strict: None,
                provenance: None,
            }
            .into()
        })
        .collect();
    let request = crate::operation::Completion::prepare(request, &w.describe()).expect("prepares");
    let encoded = w.encode(request, Mode::Unary).expect("encodes");
    crate::test_utils::json_body(&encoded.request)
}

#[cfg(not(target_family = "wasm"))]
fn streamed(
    model: &str,
    frames: &[&str],
) -> crate::driver::Model<GenerateContent, crate::test_utils::MockStreamingClient> {
    let sse_bytes = bytes::Bytes::from(
        frames
            .iter()
            .map(|f| format!("data: {f}\n\n"))
            .collect::<String>(),
    );
    crate::driver::Model::new(
        wire(model),
        crate::test_utils::MockStreamingClient { sse_bytes },
    )
}

#[cfg(not(target_family = "wasm"))]
async fn collect_stream(
    frames: &[&str],
) -> (
    Vec<Result<crate::streaming::Item<crate::streaming::StreamEvent>, ErrorReport>>,
    bool,
) {
    use futures::StreamExt;

    let model = streamed(FLASH_25, frames);
    let mut stream = model
        .stream(CompletionRequest::new("hello"))
        .expect("stream should open");
    let mut items = Vec::new();
    while let Some(item) = stream.next().await {
        items.push(item.map_err(|e| ErrorReport::from(&e)));
    }
    (items, stream.finish().await.is_ok())
}

#[test]
fn test_deserialize_stream_response_with_usage_only_chunk() {
    let usage_only = json!({
        "responseId": "response-123",
        "modelVersion": "gemini-2.0-flash-001",
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15}
    });
    let response = decode(
        &wire(FLASH_25),
        Mode::Streaming,
        [
            frame(usage_only),
            frame(model_reply(json!([{"text": "ok"}]))),
        ],
    )
    .expect("the reply decodes");

    assert_eq!(response.response_id(), Some("response-123"));
    assert_eq!(response.model(), Some("gemini-2.0-flash-001"));
    assert_eq!(response.text(), "ok");
    assert_eq!(
        (
            response.usage.input_tokens,
            response.usage.output_tokens,
            response.usage.total_tokens
        ),
        (Some(10), Some(5), Some(15))
    );
}

#[test]
fn test_deserialize_stream_response_with_multiple_text_parts() {
    let response = decoded(model_reply(json!([
        {"text": "Hello, "}, {"text": "world!"}, {"text": " How are you?"}
    ])))
    .expect("the reply decodes");
    let [AssistantContent::Text(text)] = response.choice.as_slice() else {
        panic!("Expected one text block: {:?}", response.choice);
    };
    assert_eq!(text.text, "Hello, world! How are you?");
    assert_eq!(
        text.native.as_ref().map(|n| &n.item),
        Some(&json!({ "text": "Hello, world! How are you?" }))
    );
}

#[test]
fn test_deserialize_stream_response_with_mixed_parts() {
    let mut reply = model_reply(json!([
        {"text": "Let me think about this...", "thought": true},
        {"text": "Here's my response: "},
        {"functionCall": {"name": "search", "args": {"query": "rust async"}}},
        {"text": "I found the answer!"}
    ]));
    reply["usageMetadata"] = json!({"promptTokenCount": 100, "candidatesTokenCount": 50, "thoughtsTokenCount": 15, "totalTokenCount": 165});
    let response = decoded(reply).expect("the reply decodes");
    let [
        AssistantContent::Reasoning(thought),
        AssistantContent::Text(text),
        AssistantContent::ToolCall(call),
        AssistantContent::Text(last),
    ] = response.choice.as_slice()
    else {
        panic!("Expected thought, text, call, text: {:?}", response.choice);
    };
    assert_eq!(
        (
            thought.text.as_str(),
            text.text.as_str(),
            call.function.name.as_str(),
            last.text.as_str()
        ),
        (
            "Let me think about this...",
            "Here's my response: ",
            "search",
            "I found the answer!"
        )
    );
    assert_eq!(response.usage.reasoning_tokens, Some(15));
}

#[test]
fn test_deserialize_stream_response_with_empty_parts() {
    let response = decoded(model_reply(json!([]))).expect("an empty reply decodes");
    assert!(response.choice.is_empty(), "{:?}", response.choice);
    assert_eq!(response.finish_reason(), Some(FinishReason::Stop));
}

#[cfg(not(target_family = "wasm"))]
#[tokio::test]
async fn blocked_prompt_stream_cases_report_verdict_and_end_stream() {
    let cases: [(&str, &[&str], &str, bool, bool, &[&str]); 3] = [
        (
            "with ratings and usage",
            &[
                r#"{"promptFeedback":{"blockReason":"PROHIBITED_CONTENT","safetyRatings":[{"category":"HARM_CATEGORY_DANGEROUS_CONTENT","probability":"HIGH"}]},"usageMetadata":{"promptTokenCount":12,"totalTokenCount":12},"modelVersion":"gemini-2.5-flash","responseId":"abc123"}"#,
            ],
            "PROHIBITED_CONTENT",
            true,
            false,
            &[
                "blocked the prompt",
                "PROHIBITED_CONTENT",
                "HARM_CATEGORY_DANGEROUS_CONTENT",
                "HIGH",
            ],
        ),
        (
            "without usage stops later frames",
            &[
                r#"{"promptFeedback":{"blockReason":"SAFETY"}}"#,
                r#"{"candidates":[{"content":{"parts":[{"text":"dead"}],"role":"model"},"finishReason":"STOP","index":0}]}"#,
            ],
            "SAFETY",
            true,
            false,
            &["SAFETY"],
        ),
        (
            "unrecognised safety category",
            &[
                r#"{"promptFeedback":{"blockReason":"OTHER","safetyRatings":[{"category":"HARM_CATEGORY_JAILBREAK","probability":"SOMEDAY"}]}}"#,
            ],
            "OTHER",
            false,
            true,
            &["block_reason=OTHER", "HARM_CATEGORY_JAILBREAK=SOMEDAY"],
        ),
    ];
    for (label, frames, code, refusal, retryable, fragments) in cases {
        let (items, finished) = collect_stream(frames).await;
        assert!(
            !finished,
            "{label}: a blocked prompt has no terminal record"
        );
        let [Err(report)] = items.as_slice() else {
            panic!("{label}: expected one refusal, got {items:?}");
        };
        assert_eq!(
            (
                report.kind,
                report.refusal,
                report.retryable,
                report.code.as_deref()
            ),
            (ErrorKind::ProviderResponse, refusal, retryable, Some(code)),
            "{label}: {report:?}"
        );
        for fragment in fragments {
            assert!(
                !report.message.contains(fragment)
                    && report
                        .provider_response_body()
                        .is_some_and(|body| body.contains(fragment)),
                "{label}: {}",
                report.message
            );
        }
    }
}

#[cfg(not(target_family = "wasm"))]
#[tokio::test]
async fn in_band_http_and_opaque_errors_preserve_classification_and_envelope() {
    for code in [400_u16, 401, 404, 429, 500, 503] {
        let body = json!({"error": {"code": code, "message": "Keep CASE", "status": "VERDICT"}})
            .to_string();
        let (items, finished) = collect_stream(&[&body]).await;
        assert!(!finished);
        let [Err(report)] = items.as_slice() else {
            panic!("{code}: {items:?}");
        };
        let unary = ErrorReport::from(ProviderError::from_http_response(
            http::StatusCode::from_u16(code).expect("HTTP error status"),
            body.clone(),
        ));
        assert_eq!(
            (report.kind, report.http_status, report.is_retryable()),
            (unary.kind, unary.http_status, unary.is_retryable())
        );
        assert_eq!(report.provider_response_body(), Some(body.as_str()));
    }
    for code in [
        json!(null),
        json!("503"),
        json!(14),
        json!(-1),
        json!(200),
        json!(700),
        json!(65536),
    ] {
        let body = json!({"error": {"code": code, "message": "unknown"}}).to_string();
        let (items, finished) = collect_stream(&[&body]).await;
        assert!(!finished);
        let [Err(report)] = items.as_slice() else {
            panic!("{code}: {items:?}");
        };
        assert_eq!(
            (report.kind, report.http_status, report.is_retryable()),
            (ErrorKind::ProviderResponse, None, false)
        );
        assert_eq!(report.provider_response_body(), Some(body.as_str()));
    }
}

#[test]
fn a_signature_only_part_joins_the_text_before_it() {
    let w = wire(FLASH_3);
    let text_then_sig = decode(
        &w,
        Mode::Streaming,
        [
            frame(model_chunk(json!([{"text": "Answer"}]), None, json!({}))),
            frame(model_chunk(
                json!([{"thoughtSignature": "c2ln"}]),
                Some("STOP"),
                json!({}),
            )),
        ],
    )
    .expect("decodes");
    assert_eq!(text_then_sig.choice.len(), 1);
    assert_eq!(
        replayed(FLASH_3, &text_then_sig).pointer("/contents/1/parts"),
        Some(&json!([{"text": "Answer", "thoughtSignature": "c2ln"}]))
    );
}

#[test]
fn a_signature_only_part_joins_the_block_beside_it() {
    let w = wire(FLASH_3);
    let after_call = decode(
        &w,
        Mode::Streaming,
        [
            frame(model_chunk(
                json!([{"functionCall": {"name": "lookup", "args": {"q": 1}, "id": "a"}}]),
                None,
                json!({}),
            )),
            frame(model_chunk(
                json!([{"thoughtSignature": "c2lnLWNhbGw="}]),
                Some("STOP"),
                json!({}),
            )),
        ],
    )
    .expect("decodes");
    assert_eq!(
        replayed(FLASH_3, &after_call).pointer("/contents/1/parts/0/thoughtSignature"),
        Some(&json!("c2lnLWNhbGw="))
    );

    let leading = decode(
        &w,
        Mode::Unary,
        [frame(model_reply(
            json!([{"thoughtSignature": "c2lnLWxlYWQ="}, {"text": "Answer"}]),
        ))],
    )
    .expect("decodes");
    assert_eq!(
        replayed(FLASH_3, &leading).pointer("/contents/1/parts"),
        Some(&json!([{"text": "Answer", "thoughtSignature": "c2lnLWxlYWQ="}]))
    );
}

#[test]
fn a_part_that_is_not_an_object_never_replays() {
    for odd in [json!(null), json!("stray")] {
        let response = decoded(model_reply(json!([odd.clone(), {"text": "hi"}]))).expect("decodes");
        assert_eq!(
            replayed(FLASH_25, &response).pointer("/contents/1/parts"),
            Some(&json!([{"text": "hi"}])),
            "{odd}"
        );
    }
}

#[test]
fn signed_runs_keep_boundaries_and_preserve_citations_and_thought_signatures() {
    let attached = decoded(model_reply(json!([
        {"text": "first"}, {"thoughtSignature": "YQ=="},
        {"text": "second", "thoughtSignature": "Yg=="}
    ])))
    .expect("decodes");
    let signed: Vec<_> = attached
        .choice
        .iter()
        .filter_map(|p| Some((p.as_text()?, p.native_item()?.str("thoughtSignature")?)))
        .collect();
    assert_eq!(signed, [("first", "YQ=="), ("second", "Yg==")]);

    let uri = "https://example.org/report";
    let cited = decoded(model_chunk(
        json!([{"text": "xé"}, {"thoughtSignature": "YQ=="}, {"text": "βy", "thoughtSignature": "Yg=="}]),
        Some("STOP"),
        json!({"citationMetadata": {"citationSources": [{"startIndex": 1, "endIndex": 5, "uri": uri}]}}),
    ))
    .expect("signed reply decodes");
    let [
        AssistantContent::Text(first),
        AssistantContent::Text(second),
    ] = cited.choice.as_slice()
    else {
        panic!("expected two signed text blocks");
    };
    let source = Source::new(SourceLocation::Url { url: uri.into() });
    for (text, quoted) in [(first, "é"), (second, "β")] {
        let [citation] = text.citations() else {
            panic!("expected one citation on {text:?}");
        };
        assert_eq!(text.cited(citation), Some(quoted));
        assert_eq!(citation.sources, std::slice::from_ref(&source));
    }

    let thoughts = decoded(model_reply(json!([
        {"thought": true, "text": "one", "thoughtSignature": "b25l"},
        {"thought": true, "text": "two", "thoughtSignature": "dHdv"},
        {"text": "answer"}
    ])))
    .expect("decodes");
    let sigs: Vec<_> = thoughts
        .choice
        .iter()
        .filter_map(|b| b.native_item()?.str("thoughtSignature"))
        .collect();
    assert_eq!(sigs, ["b25l", "dHdv"]);

    let runs_reply = decoded(model_reply(json!([
        {"thoughtSignature": "YQ=="}, {"text": "a"}, {"text": "b"},
        {"text": "c", "thoughtSignature": "Yw=="},
        {"executableCode": {"code": "pass"}},
        {"text": "d"}, {"text": "e", "thoughtSignature": "ZQ=="}
    ])))
    .expect("decodes");
    let runs: Vec<_> = runs_reply
        .choice
        .iter()
        .filter_map(|b| {
            let native = b.native_item()?;
            Some((
                b.as_text()?,
                native.str("text"),
                native.str("thoughtSignature"),
            ))
        })
        .collect();
    assert_eq!(
        runs,
        [
            ("ab", Some("ab"), Some("YQ==")),
            ("c", Some("c"), Some("Yw==")),
            ("de", Some("de"), Some("ZQ=="))
        ]
    );
}

#[cfg(not(target_family = "wasm"))]
#[tokio::test]
async fn a_reply_cut_short_relays_the_usage_its_chunks_reported() {
    use crate::streaming::Relayed;
    use futures::StreamExt;

    let chunk = |text: &str, output: u64| {
        json!({
            "candidates": [{"content": {"parts": [{"text": text}], "role": "model"}}],
            "usageMetadata": {"promptTokenCount": 23, "candidatesTokenCount": output}
        })
        .to_string()
    };
    let (first, second) = (chunk("The answer", 2), chunk(" is", 4));
    let Ok(stream) = streamed(FLASH_25, &[&first, &second]).stream(CompletionRequest::new("hello"))
    else {
        return;
    };
    let relayed: Vec<_> = stream.into_relay().collect().await;
    let reported: Vec<_> = relayed
        .iter()
        .filter_map(|i| match i {
            Ok(Relayed::Usage(u)) => Some((u.input_tokens, u.output_tokens)),
            _ => None,
        })
        .collect();
    assert_eq!(reported.last(), Some(&(Some(23), Some(4))), "{relayed:?}");
    assert!(
        !relayed.iter().any(|i| matches!(i, Ok(Relayed::Done(_)))),
        "{relayed:?}"
    );
}

#[test]
fn null_usage_metadata_does_not_clobber_earlier_usage() {
    let mut first = model_reply(json!([{"text": "ok"}]));
    first["usageMetadata"] =
        json!({"promptTokenCount": 7, "candidatesTokenCount": 3, "totalTokenCount": 10});
    let trailing = json!({"usageMetadata": null, "candidates": []});
    let response = decode(
        &wire(FLASH_25),
        Mode::Streaming,
        [frame(first), frame(trailing)],
    )
    .expect("decodes");
    assert_eq!(
        (
            response.usage.input_tokens,
            response.usage.output_tokens,
            response.usage.total_tokens
        ),
        (Some(7), Some(3), Some(10))
    );
}
