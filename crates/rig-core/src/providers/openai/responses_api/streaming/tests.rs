use futures::StreamExt;
use serde_json::{Value, json};

use super::{ResponsesDecoder, classify_responses_payload};
use crate::completion::{
    CompletionRequest, CompletionResponse, Cost, FinishReason, ToolDefinition,
};
use crate::driver::{Decoded, feed_frames};
use crate::error::{ErrorKind, ErrorReport};
use crate::json_utils::remove_preserving_order;
use crate::message::{AssistantContent, CallId, Message, Source, SourceLocation, StopReason};
use crate::operation::Completion;
use crate::providers::openai::OpenAIConfig;
use crate::providers::openai::responses_api::wire::Responses;
use crate::providers::openai::tests::support::{
    added_call, argument_delta, completed_with, done_call, frames, item_done, output_function_call,
    output_message as message, output_reasoning as reasoning, responses_wire, sample_response,
};
use crate::providers::openai::wire::chat::finish::tests::{
    sse_bytes_from_data_lines, sse_bytes_from_json_events,
};
use crate::streaming::{Item, PartKind, StreamEvent};
use crate::test_utils::{MockStreamingClient, SequencedStreamingHttpClient, TraceCapture};
use crate::wire::{Mode, Operation, Wire, WireEvent, WireFrame};

fn wire() -> Responses {
    responses_wire("gpt-5.4")
}

fn function_call(id: &str, call_id: &str, arguments: &str) -> Value {
    output_function_call(id, call_id, "lookup", arguments)
}

fn failed_event(code: &str, message: &str, sequence: u64) -> Value {
    let mut response = sample_response("failed");
    response["error"] = json!({ "code": code, "message": message });
    json!({ "type": "response.failed", "sequence_number": sequence, "response": response })
}

async fn responses_stream<H>(http: H) -> crate::streaming::Streamed<Completion>
where
    H: crate::driver::Transport<Responses>,
{
    let model = crate::driver::Model::new(wire(), http);
    model
        .stream(CompletionRequest::new("hello"))
        .expect("stream should start")
}

async fn responses_stream_of(events: &[Value]) -> crate::streaming::Streamed<Completion> {
    responses_stream(MockStreamingClient {
        sse_bytes: sse_bytes_from_json_events(events),
    })
    .await
}

fn decoded_body(body: &str) -> Decoded<Completion> {
    let frames: Vec<WireFrame> = body
        .lines()
        .filter_map(|line| line.strip_prefix("data:").map(str::trim))
        .filter(|data| !data.is_empty() && *data != "[DONE]")
        .map(|data| WireFrame::Text(data.to_owned()))
        .collect();
    feed_frames!(ResponsesDecoder::new(), "openai", frames)
}

fn body_of(events: &[Value]) -> String {
    events.iter().map(|e| format!("data: {e}\n")).collect()
}

fn texts_of(events: &[&StreamEvent]) -> Vec<String> {
    events
        .iter()
        .filter_map(|event| match event {
            StreamEvent::Text { text, .. } => Some(text.clone()),
            _ => None,
        })
        .collect()
}

async fn first_error_from_event(event: Value) -> ErrorReport {
    let mut stream = responses_stream_of(&[event]).await;
    let error = stream
        .next()
        .await
        .expect("stream should yield an item")
        .expect_err("stream should surface a provider error");
    ErrorReport::from(&error)
}

async fn flushed_tool_call_then_error(
    stream: &mut crate::streaming::Streamed<Completion>,
) -> (crate::message::ToolCall, ErrorReport) {
    let mut tool_call = None;
    let err = loop {
        match stream
            .next()
            .await
            .expect("stream should yield the flushed tool call, then the error")
        {
            Ok(Item::Event(
                StreamEvent::Start {
                    kind: PartKind::ToolCall,
                    ..
                }
                | StreamEvent::Arguments { .. },
            )) => {}
            Ok(Item::Event(StreamEvent::End {
                content: AssistantContent::ToolCall(call),
                ..
            })) => tool_call = Some(call),
            Ok(other) => panic!("expected the flushed tool call first, got {other:?}"),
            Err(err) => break ErrorReport::from(&err),
        }
    };
    let tool_call = tool_call.expect("the flushed tool call must precede the terminal error");
    assert!(
        stream.next().await.is_none(),
        "nothing may follow the terminal error"
    );
    (tool_call, err)
}

fn whole(output: &[Value]) -> Vec<WireFrame> {
    let mut body = sample_response("completed");
    body["output"] = json!(output);
    vec![WireFrame::Text(body.to_string())]
}

fn decode(mode: Mode, frames: Vec<WireFrame>) -> CompletionResponse {
    crate::test_utils::decode_reply(
        &wire(),
        &CompletionRequest::new("hello"),
        mode,
        frames,
        Value::Null,
    )
    .expect("the reply decodes")
}

fn halves(text: &str) -> [String; 2] {
    let cut = text
        .char_indices()
        .map(|(at, _)| at)
        .nth(text.chars().count() / 2)
        .unwrap_or(text.len());
    [text[..cut].to_owned(), text[cut..].to_owned()]
}

fn restated(output: &[Value]) -> Vec<Value> {
    let mut body = sample_response("completed");
    body["output"] = json!(output);
    restated_body(&body)
}

fn restated_body(body: &Value) -> Vec<Value> {
    let mut created = body.clone();
    created["status"] = json!("in_progress");
    created["output"] = json!([]);
    let mut events =
        vec![json!({"type": "response.created", "sequence_number": 0, "response": created})];
    let output = body["output"].as_array().cloned().unwrap_or_default();
    for (index, item) in output.iter().enumerate() {
        let mut added = item.clone();
        match item["type"].as_str() {
            Some("message") => {
                added["content"] = json!([]);
                added["status"] = json!("in_progress");
            }
            Some("reasoning") => {
                added["summary"] = json!([]);
                if let Some(added) = added.as_object_mut() {
                    remove_preserving_order(added, "content");
                    remove_preserving_order(added, "encrypted_content");
                }
            }
            Some("function_call") => added["arguments"] = json!(""),
            _ => {}
        }
        events.push(json!({"type": "response.output_item.added", "output_index": index, "sequence_number": events.len(), "item": added}));
        let mut delta = |kind: &str, part: (&str, usize), text: &str| {
            for half in halves(text) {
                events.push(json!({"type": kind, "item_id": item["id"], "output_index": index, part.0: part.1, "sequence_number": events.len(), "delta": half}));
            }
        };
        match item["type"].as_str() {
            Some("message") => {
                for (at, part) in item["content"].as_array().into_iter().flatten().enumerate() {
                    match part["type"].as_str() {
                        Some("refusal") => delta(
                            "response.refusal.delta",
                            ("content_index", at),
                            part["refusal"].as_str().unwrap_or_default(),
                        ),
                        _ => delta(
                            "response.output_text.delta",
                            ("content_index", at),
                            part["text"].as_str().unwrap_or_default(),
                        ),
                    }
                }
            }
            Some("reasoning") => {
                for (at, part) in item["summary"].as_array().into_iter().flatten().enumerate() {
                    delta(
                        "response.reasoning_summary_text.delta",
                        ("summary_index", at),
                        part["text"].as_str().unwrap_or_default(),
                    );
                }
            }
            Some("function_call") => delta(
                "response.function_call_arguments.delta",
                ("content_index", 0),
                item["arguments"].as_str().unwrap_or_default(),
            ),
            _ => {}
        }
        events.push(item_done(index as u64, events.len() as u64, item.clone()));
    }
    events.push(
        json!({"type": "response.completed", "sequence_number": events.len(), "response": body}),
    );
    events
}

fn every_kind() -> Vec<Value> {
    vec![
        reasoning("rs_1", &["Planning.", "Checking twice."]),
        message("msg_1", "Looking it up."),
        function_call("fc_1", "call_1", r#"{"q":"rig"}"#),
        json!({"type": "custom_tool_call", "id": "ctc_1", "call_id": "call_2", "name": "apply_patch", "input": "*** Begin Patch"}),
        json!({"type": "web_search_call", "id": "ws_1", "status": "completed", "action": {"type": "search", "query": "rig"}}),
        json!({"type": "compaction", "id": "cmp_1", "encrypted_content": "compacted"}),
        json!({"type": "computer_call", "id": "cu_1", "call_id": "call_3", "action": {"type": "click", "x": 1, "y": 2}, "status": "completed"}),
        json!({
            "type": "message", "id": "msg_2", "role": "assistant", "status": "completed",
            "phase": "final_answer", "future_field": {"nested": [1, 2]},
            "content": [
                {"type": "output_text", "annotations": [{"type": "url_citation", "url": "https://rig.rs"}], "text": "Rig is "},
                {"type": "refusal", "refusal": "all I can say."},
            ],
        }),
        json!({"type": "future_item", "id": "fut_1", "payload": {"kept": true}}),
    ]
}

fn natives(response: &CompletionResponse) -> Vec<Value> {
    response
        .choice
        .iter()
        .map(|block| match block {
            AssistantContent::Opaque(opaque) => opaque.item.clone(),
            block => block.native_item().cloned().unwrap_or_default(),
        })
        .collect()
}

fn encoded_input(wire: &Responses, mut request: CompletionRequest) -> Vec<Value> {
    let mut tools: Vec<ToolDefinition> = Vec::new();
    for call in request
        .chat_history
        .iter()
        .filter_map(|m| match &**m {
            Message::Assistant(turn) => Some(turn.tool_calls()),
            _ => None,
        })
        .flatten()
    {
        if !tools.iter().any(|t| t.name == call.function.name) {
            tools.push(ToolDefinition::new(
                call.function.name.clone(),
                "A tool",
                json!({"type": "object"}),
            ));
        }
    }
    request
        .tools
        .extend(tools.into_iter().map(std::sync::Arc::new));
    let request = Completion::prepare(request, &wire.describe()).expect("the history is valid");
    let encoded = wire
        .encode(request, Mode::Unary)
        .expect("the request encodes");
    crate::test_utils::json_body(&encoded.request)["input"]
        .as_array()
        .cloned()
        .unwrap_or_default()
}

fn replayed_input(response: &CompletionResponse) -> Vec<Value> {
    let Some(Message::Assistant(turn)) = response.message() else {
        panic!("the reply is an assistant turn");
    };
    let mut request = CompletionRequest::new("next");
    request.chat_history = vec![
        Message::user("q").into(),
        Message::Assistant(turn).into(),
        Message::user("next").into(),
    ];
    encoded_input(&wire(), request)
}

fn without_indices(mut events: Vec<Value>) -> Vec<Value> {
    for event in &mut events {
        if let Some(event) = event.as_object_mut() {
            remove_preserving_order(event, "output_index");
        }
    }
    events
}

fn replayed_ids(response: &CompletionResponse) -> Vec<Value> {
    replayed_input(response)
        .iter()
        .filter_map(|item| item.get("id").cloned())
        .collect()
}

fn call_events(decoded: &Decoded<Completion>) -> Vec<String> {
    decoded
        .events()
        .into_iter()
        .map(|event| match event {
            StreamEvent::Start { part, name, .. } => format!(
                "{}:start:{}",
                part.index(),
                name.as_ref().map_or("", |n| n.as_str())
            ),
            StreamEvent::Arguments { part, json } => format!("{}:args:{json}", part.index()),
            StreamEvent::Text { part, text } => format!("{}:text:{text}", part.index()),
            StreamEvent::Reasoning { part, .. } => format!("{}:reasoning", part.index()),
            StreamEvent::End { part, content } => match content {
                AssistantContent::ToolCall(call) => {
                    format!("{}:end:{}", part.index(), call.function.arguments_value())
                }
                _ => format!("{}:end", part.index()),
            },
        })
        .collect()
}

fn recorded_whole_replies(provider: &str) -> Vec<Value> {
    let mut replies = Vec::new();
    let mut stack = vec![
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../rig-cassette/fixtures/cassettes")
            .join(provider),
    ];
    while let Some(dir) = stack.pop() {
        for path in std::fs::read_dir(&dir)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
        {
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            for reply in text.split("\nthen:").skip(1) {
                let Some(body) = reply.split_once("  body: ").map(|(_, b)| b) else {
                    continue;
                };
                let documents: Vec<Value> = match body.strip_prefix("|+\n") {
                    Some(block) => block
                        .lines()
                        .take_while(|l| l.starts_with("    ") || l.trim().is_empty())
                        .filter_map(|l| l.trim().strip_prefix("data:"))
                        .filter_map(|d| serde_json::from_str::<Value>(d.trim()).ok())
                        .filter(|e| e["type"] == "response.completed")
                        .map(|e| e["response"].clone())
                        .collect(),
                    None => body
                        .lines()
                        .next()
                        .map(|l| l.trim().trim_matches('\'').replace("''", "'"))
                        .and_then(|j| serde_json::from_str::<Value>(&j).ok())
                        .into_iter()
                        .collect(),
                };
                replies.extend(documents.into_iter().filter(|d| {
                    d["object"] == "response"
                        && d["status"] == "completed"
                        && d["output"].is_array()
                }));
            }
        }
    }
    replies
}

fn cited_message() -> Value {
    json!({
        "type": "message", "id": "msg_cited", "role": "assistant", "status": "completed",
        "content": [
            {
                "type": "output_text", "text": "Rig is a Rust library. ",
                "annotations": [
                    { "type": "url_citation", "start_index": 0, "end_index": 22, "url": "https://rig.rs", "title": "Rig" },
                    { "type": "file_citation", "index": 22, "file_id": "file-1", "filename": "notes.md" },
                ],
            },
            {
                "type": "output_text", "text": "See the chart.",
                "annotations": [
                    { "type": "container_file_citation", "start_index": 0, "end_index": 14, "container_id": "cntr_1", "file_id": "cfile_2", "filename": "chart.png" },
                    { "type": "file_path", "index": 14, "file_id": "file-3" },
                    { "type": "future_citation", "index": 0 },
                    { "type": "url_citation", "start_index": 0, "end_index": 3 },
                ],
            },
        ],
    })
}

fn cited_sources(response: &CompletionResponse) -> Vec<Vec<Source>> {
    response
        .choice
        .iter()
        .filter_map(|block| match block {
            AssistantContent::Text(text) => Some(text.citations().to_vec()),
            _ => None,
        })
        .flatten()
        .map(|citation| {
            assert_eq!(citation.span, None, "the offsets' unit is undocumented");
            citation.sources
        })
        .collect()
}

#[test]
fn classify_unknown_event_type_is_unknown() {
    let frame = json!({"type": "response.web_search_call.searching", "output_index": 0, "sequence_number": 1}).to_string();
    assert!(matches!(
        classify_responses_payload(&frame),
        WireEvent::Unknown { event_type, .. } if event_type == "response.web_search_call.searching"
    ));
}

#[test]
fn classify_keepalive_is_known() {
    let frame = json!({"type": "keepalive", "sequence_number": 7}).to_string();
    assert!(matches!(
        classify_responses_payload(&frame),
        WireEvent::Known(super::ResponsesEvent::Frame { kind, .. }) if kind == "keepalive"
    ));
}

#[tokio::test]
async fn only_unrecognized_metadata_events_surface_as_unknown() {
    let _isolation = crate::test_utils::scoped_tracing_subscriber_guard().await;
    let capture = TraceCapture::default();
    let _guard = tracing::subscriber::set_default(capture.subscriber());
    let future = json!({"type":"response.metadata.delta", "delta":"not output"});
    let mut events = restated(&[message("m", "abcd")]);
    events.insert(3, json!({"type":"response.metadata", "metadata":[42]}));
    events.insert(4, future.clone());
    let mut stream = responses_stream_of(&events).await;
    let mut unknown = Vec::new();
    while let Some(item) = stream.next().await {
        if let Item::Unknown(payload) = item.expect("valid event") {
            unknown.push(payload.value().clone());
        }
    }
    assert_eq!(
        stream.finish().await.expect("complete reply").text(),
        "abcd"
    );
    assert_eq!(unknown, [future]);
    let warnings: Vec<_> = capture
        .events()
        .into_iter()
        .filter(|e| e.level == tracing::Level::WARN)
        .filter_map(|e| e.fields.get("kind").cloned())
        .collect();
    assert_eq!(warnings, [json!("response.metadata.delta")]);
}

#[tokio::test]
async fn response_failed_chunk_surfaces_provider_error_without_empty_code_prefix() {
    let err = first_error_from_event(failed_event("", "maximum context length exceeded", 1)).await;
    assert_eq!(
        (err.kind, err.http_status),
        (ErrorKind::ProviderResponse, None)
    );
    assert!(err.provider_response_body().is_some_and(
        |b| b.contains("response.failed") && b.contains("maximum context length exceeded")
    ));
}

#[tokio::test]
async fn response_failed_chunk_surfaces_provider_error_with_code_prefix() {
    let err = first_error_from_event(failed_event(
        "context_length_exceeded",
        "maximum context length exceeded",
        1,
    ))
    .await;
    assert_eq!(
        (err.kind, err.http_status),
        (ErrorKind::ProviderResponse, None)
    );
    assert!(err.provider_response_body().is_some_and(|b| {
        b.contains("response.failed")
            && b.contains("context_length_exceeded")
            && b.contains("maximum context length exceeded")
    }));
}

#[tokio::test]
async fn response_failed_with_a_transient_code_is_retryable() -> anyhow::Result<()> {
    for code in ["server_error", "rate_limit_exceeded"] {
        let err = first_error_from_event(failed_event(code, "try again", 1)).await;
        anyhow::ensure!(err.retryable, "{code} must be retryable: {err:?}");
    }
    Ok(())
}

#[tokio::test]
async fn an_error_event_with_a_transient_code_is_retryable() -> anyhow::Result<()> {
    let event = json!({"type": "error", "error": {"message": "boom", "code": "server_error", "type": "server_error"}});
    let err = first_error_from_event(event).await;
    anyhow::ensure!(err.retryable, "server_error must be retryable: {err:?}");
    Ok(())
}

#[tokio::test]
async fn streaming_error_event_preserves_full_payload_in_live_loop() {
    let payload = json!({"type": "error", "error": {"message": "boom", "code": "server_error", "type": "server_error"}});
    let mut stream = responses_stream_of(&[payload]).await;
    let err = ErrorReport::from(&stream.next().await.expect("item").expect_err("error"));
    assert_eq!(
        (err.kind, err.http_status),
        (ErrorKind::ProviderResponse, None)
    );
    assert!(
        err.provider_response_body()
            .is_some_and(|b| b.contains("\"type\":\"error\"") && b.contains("boom"))
    );
    assert!(
        stream.next().await.is_none(),
        "stream should terminate after error event"
    );
}

#[tokio::test]
async fn streaming_non_http_transport_error_stays_a_transport_error() {
    let chunks = vec![Err(crate::http_client::Error::InvalidContentType(
        http::HeaderValue::from_static("application/json"),
    ))];
    let mut stream = responses_stream(SequencedStreamingHttpClient::new(chunks)).await;
    let err = ErrorReport::from(&stream.next().await.expect("item").expect_err("error"));
    assert_eq!(
        err.to_string(),
        "HttpError: Invalid content type was returned: \"application/json\""
    );
    assert_eq!(
        (err.kind, err.provider_response_body(), err.http_status),
        (ErrorKind::Http, None, None)
    );
}

#[test]
fn raw_reasoning_text_is_not_written_into_the_item_as_a_summary() {
    let done = json!({"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "ENC", "status": "completed"});
    let decoded = decoded_body(&body_of(&[
        json!({"type": "response.output_item.added", "output_index": 0, "sequence_number": 1, "item": {"type": "reasoning", "id": "rs_1", "summary": []}}),
        json!({"type": "response.reasoning_text.delta", "output_index": 0, "item_id": "rs_1", "content_index": 0, "sequence_number": 2, "delta": "raw chain"}),
        item_done(0, 3, done.clone()),
        completed_with(4, json!([done.clone()])),
    ]));
    let ended = decoded.ended();
    let [AssistantContent::Reasoning(reasoning)] = ended.as_slice() else {
        panic!("one reasoning part: {:?}", decoded.events());
    };
    assert_eq!(reasoning.text, "raw chain");
    assert_eq!(ended[0].native_item(), Some(&done));
}

#[tokio::test]
async fn response_failed_follows_the_delivered_tool_call() {
    let call_done = item_done(
        0,
        1,
        output_function_call("fc_123", "call_123", "example_tool", "{}"),
    );
    let mut stream = responses_stream_of(&[
        call_done,
        failed_event("server_error", "response stream failed", 2),
    ])
    .await;
    let (tool_call, err) = flushed_tool_call_then_error(&mut stream).await;
    assert_eq!(tool_call.id, CallId::from_wire("call_123"));
    assert_eq!(
        tool_call.native.as_ref().map(|n| &n.item["id"]),
        Some(&json!("fc_123"))
    );
    assert_eq!(tool_call.function.name, "example_tool");
    assert_eq!(
        (err.kind, err.http_status),
        (ErrorKind::ProviderResponse, None)
    );
    assert!(
        err.provider_response_body()
            .is_some_and(|b| b.contains("response.failed") && b.contains("response stream failed"))
    );
    assert!(stream.finish().await.is_err());
}

#[tokio::test]
async fn a_transport_error_follows_the_delivered_tool_call() {
    let call_done = item_done(
        0,
        1,
        output_function_call("fc_123", "call_123", "example_tool", "{}"),
    );
    let chunks = vec![
        Ok(sse_bytes_from_data_lines([call_done.to_string()])),
        Err(crate::http_client::Error::non_success_with_details(
            http::StatusCode::BAD_GATEWAY,
            http::HeaderMap::new(),
            r#"{"error":{"message":"upstream unavailable"}}"#.to_string(),
        )),
    ];
    let mut stream = responses_stream(SequencedStreamingHttpClient::new(chunks)).await;
    let (tool_call, err) = flushed_tool_call_then_error(&mut stream).await;
    assert_eq!(tool_call.id, CallId::from_wire("call_123"));
    assert_eq!(
        tool_call.native.as_ref().map(|n| &n.item["id"]),
        Some(&json!("fc_123"))
    );
    assert_eq!(
        err.http_status,
        Some(http::StatusCode::BAD_GATEWAY.as_u16())
    );
    assert!(stream.finish().await.is_err());
}

#[tokio::test]
async fn refusal_content_part_frames_are_no_ops_and_refusal_text_streams() {
    let events = [
        json!({"type": "response.content_part.added", "item_id": "msg_1", "output_index": 0, "content_index": 0, "sequence_number": 1, "part": {"type": "refusal", "refusal": ""}}),
        json!({"type": "response.refusal.delta", "item_id": "msg_1", "output_index": 0, "content_index": 0, "sequence_number": 2, "delta": "I can't help with that."}),
        json!({"type": "response.content_part.done", "item_id": "msg_1", "output_index": 0, "content_index": 0, "sequence_number": 3, "part": {"type": "refusal", "refusal": "I can't help with that."}}),
        json!({"type": "response.content_part.added", "item_id": "rs_1", "output_index": 1, "content_index": 0, "sequence_number": 4, "part": {"type": "reasoning_text", "text": ""}}),
        completed_with(5, json!([])),
    ];
    let decoded = decoded_body(&body_of(&events));
    assert_eq!(texts_of(&decoded.events()), ["I can't help with that."]);
    assert!(decoded.outcome.is_ok());
}

#[test]
fn a_cut_off_call_keeps_what_its_arguments_state() {
    let delta = json!({"type": "response.function_call_arguments.delta", "item_id": "fc_1", "output_index": 0, "sequence_number": 1, "delta": "{\"x\":481"});
    let done = item_done(
        0,
        2,
        json!({"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "add", "arguments": "{\"x\":481", "status": "incomplete"}),
    );
    let mut response = sample_response("incomplete");
    response["incomplete_details"] = json!({"reason": "max_output_tokens"});
    response["output"] = json!([done["item"]]);
    let end = json!({"type": "response.incomplete", "sequence_number": 3, "response": response});
    for events in [vec![delta, done.clone(), end.clone()], vec![done, end]] {
        let decoded = decoded_body(&body_of(&events));
        let calls: Vec<_> = decoded
            .ended()
            .into_iter()
            .filter_map(|c| match c {
                AssistantContent::ToolCall(call) => Some((
                    call.function.arguments_value(),
                    call.function.invalid_arguments,
                )),
                _ => None,
            })
            .collect();
        assert_eq!(
            calls,
            [(json!({"x": 481}), Some("{\"x\":481".to_owned()))],
            "{:?}",
            decoded.events()
        );
    }
}

#[test]
fn streaming_error_event_preserves_full_payload() {
    let payload = r#"{"type":"error","error":{"message":"boom","code":"server_error","type":"server_error"}}"#;
    let err = decoded_body(&format!("data: {payload}\n"))
        .outcome
        .expect_err("error");
    assert_eq!(
        (err.provider_response_status(), err.provider_response_body()),
        (None, Some(payload))
    );
    assert_eq!(
        err.provider_response_json()
            .expect("json")
            .expect("present")["error"]["code"],
        "server_error"
    );
}

#[tokio::test]
async fn done_sentinel_is_ignored_without_debug_parse_noise() {
    let mut response = sample_response("completed");
    response["usage"] = json!({"input_tokens": 4, "output_tokens": 2, "total_tokens": 6, "output_tokens_details": {"reasoning_tokens": 0}});
    let _isolation = crate::test_utils::scoped_tracing_subscriber_guard().await;
    let capture = TraceCapture::default();
    let _guard = tracing::subscriber::set_default(capture.subscriber());

    let mut stream = responses_stream(MockStreamingClient {
        sse_bytes: bytes::Bytes::from(format!(
            "data: {}\n\ndata: [DONE]\n\n",
            json!({"type": "response.completed", "sequence_number": 1, "response": response})
        )),
    })
    .await;
    while let Some(item) = stream.next().await {
        item.expect("stream should complete successfully");
    }
    let usage = stream
        .finish()
        .await
        .expect("expected final response")
        .usage;
    assert_eq!(
        (usage.input_tokens, usage.output_tokens, usage.total_tokens),
        (Some(4), Some(2), Some(6))
    );
    assert!(
        !capture.events().iter().any(|e| e
            .message()
            .contains("Couldn't deserialize SSE data as StreamingCompletionChunk")),
        "expected [DONE] to bypass parse-failure debug path"
    );
}

#[tokio::test]
async fn a_malformed_frame_ends_the_reply() {
    let delta = json!({"type": "response.output_text.delta", "content_index": 0, "delta": "hello", "item_id": "msg_1", "logprobs": [], "output_index": 0, "sequence_number": 1});
    let mut stream = responses_stream(MockStreamingClient {
        sse_bytes: sse_bytes_from_data_lines([
            delta.to_string(),
            "{not valid json".to_string(),
            completed_with(2, json!([])).to_string(),
        ]),
    })
    .await;
    let (mut text, mut error) = (String::new(), None);
    while let Some(item) = stream.next().await {
        match item {
            Ok(Item::Event(StreamEvent::Text { text: chunk, .. })) => text.push_str(&chunk),
            Ok(_) => {}
            Err(err) => error = Some(err),
        }
    }
    assert_eq!(text, "hello");
    assert_eq!(error.expect("malformed error").kind(), ErrorKind::Json);
    assert!(stream.finish().await.is_err());
}

#[test]
fn empty_item_ids_identify_nothing_and_do_not_panic() {
    let decoded = decoded_body(&body_of(&[
        json!({"type": "response.output_text.delta", "item_id": "", "output_index": 0, "content_index": 0, "sequence_number": 1, "delta": "still text"}),
        item_done(
            0,
            2,
            json!({"type": "message", "id": "", "role": "assistant", "status": "completed", "content": []}),
        ),
    ]));
    assert_eq!(texts_of(&decoded.events()), ["still text"]);
}

#[test]
fn a_whole_reply_and_its_restatement_as_a_stream_agree() {
    for output in [
        every_kind(),
        vec![message("msg_1", "Just text.")],
        vec![
            reasoning("rs_1", &[]),
            function_call("fc_1", "call_1", ""),
            function_call("fc_2", "call_2", r#"{"nested":{"deep":[1,2]}}"#),
        ],
    ] {
        crate::test_utils::history::assert_restated_agrees(
            &wire(),
            whole(&output),
            frames(&restated(&output)),
        );
    }
}

#[test]
fn an_incomplete_turn_reports_why_unless_the_token_limit_cut_it() {
    for (reason, stop) in [
        ("max_output_tokens", StopReason::Length),
        (
            "content_filter",
            StopReason::Error("Provider finish_reason: content_filter".into()),
        ),
        (
            "max_tool_calls",
            StopReason::Error("Response incomplete: max_tool_calls".into()),
        ),
    ] {
        let mut body = sample_response("incomplete");
        body["incomplete_details"] = json!({"reason": reason});
        body["output"] = json!([message("msg_1", "partial")]);
        let response = decode(Mode::Unary, frames(&[body]));
        assert_eq!(
            (response.stop(), response.text()),
            (stop, "partial".into()),
            "{reason}"
        );
    }
}

#[test]
fn a_reply_names_the_model_and_response_it_came_from() {
    let response = decode(Mode::Unary, whole(&[message("msg_1", "hi")]));
    let Some(Message::Assistant(turn)) = response.message() else {
        panic!("one assistant turn")
    };
    let origin = turn.origin.expect("origin");
    assert_eq!(
        (
            origin.api.as_str(),
            origin.provider.as_str(),
            origin.model.as_str(),
            origin.response_id.as_deref()
        ),
        ("openai.responses", "openai", "gpt-5.4", Some("resp_123"))
    );
}

#[test]
fn every_recorded_whole_reply_agrees_with_its_restatement_as_a_stream() {
    let mut checked = 0;
    for (provider, wire) in [
        ("openai", wire()),
        ("xai", wire()),
        ("copilot", wire()),
        (
            "chatgpt",
            OpenAIConfig::with_key(&crate::providers::chatgpt::DIALECT, "token")
                .responses("gpt-5.4"),
        ),
    ] {
        for body in recorded_whole_replies(provider) {
            crate::test_utils::history::assert_restated_agrees(
                &wire,
                [WireFrame::Text(body.to_string())],
                frames(&restated_body(&body)),
            );
            checked += 1;
        }
    }
    assert!(checked > 100, "the family records whole replies: {checked}");
}

#[test]
fn a_failed_or_cancelled_reply_ends_in_an_error() {
    for status in ["failed", "cancelled"] {
        let mut body = sample_response(status);
        body["output"] = json!([message("msg_1", "partial")]);
        let response = decode(Mode::Unary, frames(&[body]));
        assert!(
            matches!(response.stop(), StopReason::Error(_)),
            "{:?}",
            response.stop()
        );
    }
}

#[test]
fn new_nested_kinds_do_not_fail_the_reply() {
    let output = vec![
        json!({"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "Think."}, {"type": "summary_image", "url": "u"}]}),
        json!({"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": "Done.", "annotations": []}, {"type": "output_audio", "transcript": "Done."}]}),
        json!({"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "lookup", "arguments": "{}", "status": "searching"}),
    ];
    for response in [
        decode(Mode::Streaming, frames(&restated(&output))),
        decode(Mode::Unary, whole(&output)),
    ] {
        assert_eq!(natives(&response), output);
    }
}

#[test]
fn every_documented_status_maps_explicitly() {
    let incomplete =
        |reason: &str| json!({"status": "incomplete", "incomplete_details": {"reason": reason}});
    let failed = |status: &str| json!({"status": status, "error": {"code": "server_error", "message": "boom"}});
    for (status, reason, fails) in [
        (
            json!({"status": "completed"}),
            Some(FinishReason::Stop),
            false,
        ),
        (
            incomplete("max_output_tokens"),
            Some(FinishReason::Length),
            false,
        ),
        (
            incomplete("content_filter"),
            Some(FinishReason::ContentFilter),
            true,
        ),
        (
            incomplete("max_tool_calls"),
            Some(FinishReason::Other("incomplete: max_tool_calls".into())),
            true,
        ),
        (
            json!({"status": "incomplete"}),
            Some(FinishReason::Other("incomplete".into())),
            true,
        ),
        (
            failed("cancelled"),
            Some(FinishReason::Other("cancelled".into())),
            true,
        ),
        (
            json!({"status": "queued"}),
            Some(FinishReason::Other("queued".into())),
            true,
        ),
        (
            json!({"status": "in_progress"}),
            Some(FinishReason::Other("in_progress".into())),
            true,
        ),
        (
            json!({"status": "paused"}),
            Some(FinishReason::Other("paused".into())),
            true,
        ),
        (json!({}), Some(FinishReason::Stop), false),
    ] {
        let mut body = status.clone();
        body["output"] = json!([message("msg_1", "Done.")]);
        let response = decode(Mode::Unary, frames(&[body]));
        assert_eq!(
            (response.finish_reason(), response.stop().is_failure()),
            (reason, fails),
            "{status}"
        );
        if status.get("error").is_some() {
            assert_eq!(
                response.stop(),
                StopReason::Error("server_error: boom".to_owned())
            );
        }
    }
}

#[test]
fn an_item_never_done_replays_from_its_fields() {
    let mut incomplete = sample_response("incomplete");
    incomplete["incomplete_details"] = json!({"reason": "max_output_tokens"});
    let events = [
        json!({"type": "response.output_item.added", "output_index": 0, "item": {"type": "reasoning", "id": "rs_1", "summary": []}}),
        json!({"type": "response.reasoning_summary_text.delta", "output_index": 0, "delta": "Thinking"}),
        json!({"type": "response.output_item.added", "output_index": 1, "item": {"type": "message", "id": "msg_1", "status": "in_progress", "role": "assistant", "content": []}}),
        json!({"type": "response.output_text.delta", "output_index": 1, "delta": "Hello there"}),
        json!({"type": "response.output_item.added", "output_index": 2, "item": {"type": "web_search_call", "id": "ws_1", "status": "in_progress"}}),
        json!({"type": "response.incomplete", "response": incomplete}),
    ];
    let response = decode(Mode::Streaming, frames(&events));
    assert_eq!(response.stop(), StopReason::Length);
    assert!(
        response
            .choice
            .iter()
            .all(|block| block.native_item().is_none())
    );
    let input = replayed_input(&response);
    let assistant: Vec<_> = input
        .iter()
        .filter(|i| i.get("role").and_then(Value::as_str) != Some("user"))
        .collect();
    assert_eq!(assistant.len(), 1, "{input:?}");
    assert_eq!(assistant[0]["content"][0]["text"], "Hello there");
    assert!(!json!(input).to_string().contains("ws_1"));
}

#[test]
fn a_call_added_but_never_done_fails_the_turn() {
    let events = [
        added_call(0, "fc_1", "call_1", "lookup"),
        argument_delta(0, "{\"q\":"),
        argument_delta(0, "\"rig\"}"),
        json!({"type": "response.function_call_arguments.done", "output_index": 0, "arguments": "{\"q\":\"rig\"}"}),
        completed_with(4, json!([])),
    ];
    assert!(decode(Mode::Streaming, frames(&events)).stop().is_failure());
    let restated = [
        added_call(0, "fc_1", "call_1", "lookup"),
        completed_with(
            1,
            json!([function_call("fc_1", "call_1", r#"{"q":"rig"}"#)]),
        ),
    ];
    let response = decode(Mode::Streaming, frames(&restated));
    assert_eq!(response.stop(), StopReason::ToolUse);
    assert_eq!(
        natives(&response),
        [function_call("fc_1", "call_1", r#"{"q":"rig"}"#)]
    );
}

#[test]
fn reasoning_message_and_call_ids_survive_an_edit_of_each_one() {
    let output = [
        reasoning("rs_1", &["Plan."]),
        json!({"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "phase": "commentary", "content": [{"type": "output_text", "text": "Looking.", "annotations": []}]}),
        function_call("fc_1", "call_1", r#"{"q":"rig"}"#),
    ];
    for edited in 0..3 {
        let mut response = decode(Mode::Unary, whole(&output));
        match response.choice.get_mut(edited) {
            Some(AssistantContent::Reasoning(r)) => r.text.push_str(" (edited)"),
            Some(AssistantContent::Text(t)) => t.text.push_str(" (edited)"),
            Some(AssistantContent::ToolCall(c)) => {
                c.function.arguments.insert("q".to_owned(), json!("edited"));
            }
            other => panic!("block {edited}: {other:?}"),
        }
        assert!(response.choice[edited].native_item().is_none());
        let input = replayed_input(&response);
        let items: Vec<_> = input.iter().filter(|i| i.get("id").is_some()).collect();
        let ids: Vec<_> = items.iter().filter_map(|i| i["id"].as_str()).collect();
        assert_eq!(ids, ["rs_1", "msg_1", "fc_1"], "edit {edited}: {input:?}");
        assert_eq!(items[1]["phase"], "commentary");
        if edited == 0 {
            assert_eq!(
                items[0]["encrypted_content"],
                output[0]["encrypted_content"]
            );
            assert_eq!(items[0]["summary"][0]["text"], "Plan. (edited)");
        }
    }
}

#[test]
fn a_stream_without_output_indices_agrees_with_its_whole_reply() {
    for output in [
        every_kind(),
        vec![
            reasoning("rs_1", &["First."]),
            message("msg_1", "Between."),
            reasoning("rs_2", &["Second."]),
            function_call("fc_1", "call_1", r#"{"q":"rig"}"#),
        ],
    ] {
        crate::test_utils::history::assert_restated_agrees(
            &wire(),
            whole(&output),
            frames(&without_indices(restated(&output))),
        );
    }
}

#[test]
fn reasoning_done_without_ciphertext_keeps_its_item_in_a_stream_without_indices() {
    let mut thought = reasoning("rs_1", &["Plan."]);
    if let Some(fields) = thought.as_object_mut() {
        remove_preserving_order(fields, "encrypted_content");
    }
    let output = [thought, message("msg_1", "Hello")];
    let response = decode(Mode::Streaming, frames(&without_indices(restated(&output))));
    assert_eq!(natives(&response), output);
    assert_eq!(replayed_ids(&response), [json!("rs_1"), json!("msg_1")]);
}

#[test]
fn a_terminal_only_item_does_not_repeat_text_streamed_without_indices() {
    let events = [
        json!({"type": "response.output_text.delta", "delta": "Hel"}),
        json!({"type": "response.output_text.delta", "delta": "lo"}),
        completed_with(
            2,
            json!([reasoning("rs_1", &["Why."]), message("msg_1", "Hello")]),
        ),
    ];
    let response = decode(Mode::Streaming, frames(&events));
    assert_eq!(response.text(), "Hello");
    assert_eq!(
        natives(&response),
        [reasoning("rs_1", &["Why."]), message("msg_1", "Hello")]
    );
}

#[test]
fn a_high_provider_index_cannot_displace_an_auto_numbered_block() {
    let output = [message("first", "one"), message("second", "two")];
    let events = [
        json!({"type": "response.output_text.delta", "delta": "one"}),
        json!({"type": "response.output_item.added", "output_index": crate::operation::completion::AUTO_INDEX, "item": {"type": "message", "id": "second"}}),
        completed_with(2, json!(output)),
    ];
    let response = decode(Mode::Streaming, frames(&events));
    assert_eq!(
        (natives(&response), response.text()),
        (output.to_vec(), "onetwo".into())
    );
}

#[test]
fn a_terminal_restatement_uses_each_streamed_slot_once() {
    let events = [
        json!({"type": "response.output_item.added", "output_index": 0, "item": {"type": "message", "id": "a"}}),
        json!({"type": "response.output_item.added", "output_index": 1, "item": {"type": "message", "id": "b"}}),
        completed_with(
            2,
            json!([
                message("b", "second"),
                message("a", "first"),
                message("a", "third"),
                message("a", "fourth")
            ]),
        ),
    ];
    assert_eq!(
        decode(Mode::Streaming, frames(&events)).text(),
        "firstsecondthirdfourth"
    );
}

#[test]
fn a_done_item_that_contradicts_its_deltas_states_the_block() {
    let output = [reasoning("rs_1", &["Plan B."]), message("msg_1", "Hello")];
    let mut events = restated(&output);
    for event in &mut events {
        match event["type"].as_str() {
            Some("response.output_text.delta") => event["delta"] = json!("Bye"),
            Some("response.reasoning_summary_text.delta") => event["delta"] = json!("Plan A"),
            _ => {}
        }
    }
    let response = decode(Mode::Streaming, frames(&events));
    assert_eq!(
        (response.text(), response.reasoning(), natives(&response)),
        ("Hello".into(), "Plan B.".into(), output.to_vec())
    );
}

#[test]
fn an_item_without_a_type_never_replays() {
    let output = [
        json!({"id": "x_1", "payload": {"n": 1}}),
        message("msg_1", "Noted."),
    ];
    for response in [
        decode(Mode::Unary, whole(&output)),
        decode(Mode::Streaming, frames(&restated(&output))),
    ] {
        assert!(matches!(response.choice.first(), Some(AssistantContent::Opaque(o)) if !o.replay));
        assert_eq!(replayed_ids(&response), [json!("msg_1")]);
    }
}

#[test]
fn response_incomplete_is_incomplete_whatever_its_status_says() {
    for (status, reason, stop) in [
        (None, Some("max_output_tokens"), Some(StopReason::Length)),
        (
            Some("completed"),
            Some("max_output_tokens"),
            Some(StopReason::Length),
        ),
        (None, None, None),
        (Some("completed"), None, None),
        (None, Some("content_filter"), None),
    ] {
        let mut response = sample_response("incomplete");
        match status {
            Some(s) => response["status"] = json!(s),
            None => {
                if let Some(f) = response.as_object_mut() {
                    remove_preserving_order(f, "status");
                }
            }
        }
        response["incomplete_details"] = json!(reason.map(|r| json!({"reason": r})));
        response["output"] = json!([message("msg_1", "partial")]);
        let events = [
            item_done(0, 1, message("msg_1", "partial")),
            json!({"type": "response.incomplete", "sequence_number": 2, "response": response}),
        ];
        let decoded = decode(Mode::Streaming, frames(&events));
        match stop {
            Some(s) => assert_eq!(decoded.stop(), s, "{status:?} {reason:?}"),
            None => assert!(decoded.stop().is_failure(), "{status:?} {reason:?}"),
        }
    }
}

#[test]
fn response_completed_keeps_a_terminal_status_its_body_states() {
    for (stated, detail, status) in [
        ("in_progress", None, "completed"),
        ("queued", None, "completed"),
        (
            "incomplete",
            Some(("incomplete_details", json!({"reason": "max_output_tokens"}))),
            "incomplete",
        ),
        (
            "failed",
            Some(("error", json!({"code": "server_error", "message": "boom"}))),
            "failed",
        ),
        ("cancelled", None, "cancelled"),
    ] {
        let mut response = sample_response(stated);
        response["output"] = json!([message("msg_1", "done")]);
        if let Some((k, v)) = detail {
            response[k] = v;
        }
        let events = [
            item_done(0, 1, message("msg_1", "done")),
            json!({"type": "response.completed", "sequence_number": 2, "response": response}),
        ];
        let stop = decode(Mode::Streaming, frames(&events)).stop();
        match status {
            "completed" => assert_eq!(stop, StopReason::Stop, "{stated}"),
            "incomplete" => assert_eq!(stop, StopReason::Length, "{stated}"),
            _ => assert!(stop.is_failure(), "{stated}: {stop:?}"),
        }
        let doc = crate::wire::document::rebuild(
            &ResponsesDecoder::default(),
            super::document::Response::default(),
            frames(&events),
        );
        assert_eq!(doc["status"], status, "{stated}");
    }
}

#[test]
fn argument_deltas_stream_before_the_done_item() {
    let events = [
        added_call(0, "fc_1", "call_1", "add"),
        argument_delta(0, "{\"x\":"),
        added_call(1, "fc_2", "call_2", "lookup"),
        argument_delta(1, "{\"q\":\"ri"),
        argument_delta(0, "1}"),
        argument_delta(1, "g\"}"),
        done_call(0, "fc_1", "call_1", "add", "{\"x\":1}"),
        done_call(1, "fc_2", "call_2", "lookup", "{\"q\":\"rig\"}"),
        completed_with(8, json!([])),
    ];
    assert_eq!(
        call_events(&decoded_body(&body_of(&events))),
        [
            "0:start:add",
            "0:args:{\"x\":",
            "1:start:lookup",
            "1:args:{\"q\":\"ri",
            "0:args:1}",
            "1:args:g\"}",
            "0:end:{\"x\":1}",
            "1:end:{\"q\":\"rig\"}"
        ]
    );
}

#[test]
fn a_done_item_sends_the_rest_or_restates_the_arguments() {
    for (done_args, expected) in [
        (
            "{\"x\":1}",
            vec![
                "0:start:add",
                "0:args:{\"x\":",
                "0:args:1}",
                "0:end:{\"x\":1}",
            ],
        ),
        (
            "{\"y\":2}",
            vec!["0:start:add", "0:args:{\"x\":", "0:end:{\"y\":2}"],
        ),
    ] {
        let events = [
            added_call(0, "fc_1", "call_1", "add"),
            argument_delta(0, "{\"x\":"),
            done_call(0, "fc_1", "call_1", "add", done_args),
            completed_with(3, json!([])),
        ];
        assert_eq!(call_events(&decoded_body(&body_of(&events))), expected);
    }
}

#[test]
fn custom_tool_input_streams_as_its_json_object() {
    let events = [
        json!({"type": "response.output_item.added", "output_index": 0, "item": {"type": "custom_tool_call", "id": "ctc_1", "call_id": "call_1", "name": "shell", "input": ""}}),
        json!({"type": "response.custom_tool_call_input.delta", "output_index": 0, "delta": "echo \"hi"}),
        json!({"type": "response.custom_tool_call_input.delta", "output_index": 0, "delta": "\"\nls"}),
        item_done(
            0,
            3,
            json!({"type": "custom_tool_call", "id": "ctc_1", "call_id": "call_1", "name": "shell", "input": "echo \"hi\"\nls", "status": "completed"}),
        ),
        completed_with(4, json!([])),
    ];
    let decoded = decoded_body(&body_of(&events));
    let fragments: Vec<&str> = decoded
        .events()
        .into_iter()
        .filter_map(|e| match e {
            StreamEvent::Arguments { json, .. } => Some(json.as_str()),
            _ => None,
        })
        .collect();
    assert!(fragments.len() >= 2, "{fragments:?}");
    assert_eq!(
        serde_json::from_str::<Value>(&fragments.concat()).ok(),
        Some(json!({"input": "echo \"hi\"\nls"}))
    );
}

#[test]
fn a_terminal_only_call_streams_the_same_fragments_as_an_announcement_and_close() {
    for item in [
        function_call("fc_a", "a", r#"{"x":1}"#),
        json!({"type":"custom_tool_call", "id":"ctc_b", "name":"lookup", "call_id":"b", "input":"one\ntwo"}),
    ] {
        let terminal = completed_with(2, json!([item]));
        let announced = [
            json!({"type":"response.output_item.added", "output_index":0, "item":item}),
            item_done(0, 1, item),
            terminal.clone(),
        ];
        let (streamed, whole) = (
            decoded_body(&body_of(&announced)),
            decoded_body(&body_of(&[terminal])),
        );
        assert!(streamed.outcome.is_ok() && whole.outcome.is_ok());
        assert_eq!(call_events(&streamed), call_events(&whole));
    }
}

#[test]
fn arguments_the_added_item_states_stream_and_an_empty_delta_is_nothing() {
    let events = [
        json!({"type": "response.output_item.added", "output_index": 0, "item": {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "add", "arguments": "{\"x\":"}}),
        argument_delta(0, ""),
        argument_delta(0, "1}"),
        done_call(0, "fc_1", "call_1", "add", "{\"x\":1}"),
        completed_with(4, json!([])),
    ];
    assert_eq!(
        call_events(&decoded_body(&body_of(&events))),
        [
            "0:start:add",
            "0:args:{\"x\":",
            "0:args:1}",
            "0:end:{\"x\":1}"
        ]
    );
}

#[test]
fn every_annotation_type_cites_the_whole_block_on_both_routes() {
    let file = |file_id: &str, filename: Option<&str>, container_id: Option<&str>| {
        vec![Source::new(SourceLocation::File {
            file_id: file_id.to_owned(),
            filename: filename.map(str::to_owned),
            container_id: container_id.map(str::to_owned),
        })]
    };
    let expected = vec![
        vec![
            Source::new(SourceLocation::Url {
                url: "https://rig.rs".to_owned(),
            })
            .title("Rig"),
        ],
        file("file-1", Some("notes.md"), None),
        file("cfile_2", Some("chart.png"), Some("cntr_1")),
        file("file-3", None, None),
    ];
    let output = [cited_message()];
    let (unary, streamed) = (
        decode(Mode::Unary, whole(&output)),
        decode(Mode::Streaming, frames(&restated(&output))),
    );
    assert_eq!(
        (cited_sources(&unary), cited_sources(&streamed)),
        (expected.clone(), expected)
    );
    assert_eq!(
        (&unary.choice, natives(&unary)),
        (&streamed.choice, output.to_vec())
    );
}

#[test]
fn a_restated_message_is_cited_once() {
    assert_eq!(
        cited_sources(&decode(
            Mode::Streaming,
            frames(&restated(&[cited_message()]))
        ))
        .len(),
        4
    );
}

#[test]
fn a_reported_cost_is_its_total_in_usd() {
    for (extra, expected) in [
        (
            json!({"cost_in_usd_ticks": 184_183_500}),
            Some(Cost::from_total(0.018_418_35)),
        ),
        (
            json!({"cost": 0.000_029_5, "cost_details": {"upstream_inference_cost": 0.000_029_5}}),
            Some(Cost::from_total(0.000_029_5)),
        ),
        (json!({"cost": "0.25"}), Some(Cost::from_total(0.25))),
        (
            json!({"cost_in_usd_ticks": 1.5e8}),
            Some(Cost::from_total(0.015)),
        ),
        (
            json!({"cost": 0.25, "cost_in_usd_ticks": 184_183_500}),
            Some(Cost::from_total(0.25)),
        ),
        (json!({"cost": null}), None),
        (json!({}), None),
    ] {
        let mut usage = json!({"input_tokens": 10, "output_tokens": 5, "total_tokens": 15});
        if let (Some(u), Some(e)) = (usage.as_object_mut(), extra.as_object()) {
            u.extend(e.clone());
        }
        assert_eq!(super::usage_of(&usage).cost, expected, "{extra}");
    }
}

#[test]
fn an_incomplete_call_in_a_completed_reply_is_not_unfinished() {
    let call = json!({"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "add", "arguments": "{\"x\":481", "status": "incomplete"});
    let events = [
        item_done(0, 1, call.clone()),
        completed_with(2, json!([call])),
    ];
    let response = decode(Mode::Streaming, frames(&events));
    assert_eq!(
        (
            response.unfinished_calls().count(),
            response.stop().is_failure(),
            response.tool_calls().count()
        ),
        (0, false, 1)
    );
}

#[test]
fn a_failed_unary_body_is_the_provider_error_its_stream_event_is() {
    let mut body = sample_response("failed");
    body["error"] = json!({"code": "rate_limit_exceeded", "message": "slow down"});
    let event = json!({"type": "response.failed", "sequence_number": 1, "response": body});
    let report = |mode, frame: &Value| {
        let decoded = crate::test_utils::decode_reply(
            &wire(),
            &CompletionRequest::new("hello"),
            mode,
            frames(std::slice::from_ref(frame)),
            Value::Null,
        );
        ErrorReport::from(&decoded.expect_err("a failed reply is an error"))
    };
    let (unary, streamed) = (report(Mode::Unary, &body), report(Mode::Streaming, &event));
    assert_eq!(
        (unary.kind, unary.code.as_deref(), unary.retryable),
        (
            ErrorKind::ProviderResponse,
            Some("rate_limit_exceeded"),
            true
        )
    );
    assert_eq!(
        (unary.kind, &unary.code, unary.retryable, unary.http_status),
        (
            streamed.kind,
            &streamed.code,
            streamed.retryable,
            streamed.http_status
        )
    );
    assert_eq!(
        serde_json::from_str::<Value>(unary.provider_response_body().expect("body")).expect("json"),
        body
    );
    body["output"] = json!([message("msg_1", "partial")]);
    assert!(decode(Mode::Unary, frames(&[body])).stop().is_failure());
}
