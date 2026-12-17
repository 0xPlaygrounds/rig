//! Matrix for raw provider response capture on Anthropic's streaming path.

use futures::StreamExt;
use rig::completion::{CompletionRequest, CompletionResponse, FinishReason};
use rig::message::AssistantContent;
use rig::providers::anthropic;
use rig::streaming::{Item, StreamEvent};
use rig_test_support::cassette_models::AnthropicModels;
use serde_json::{Value, json};

use super::super::support::{
    assert_ids_match_recording, canonical_without_raw, recorded_request_id_headers,
    with_anthropic_cassette,
};
use super::raw_capture_matrix::{
    IMMEDIATE_PROMPT, assert_raw_round_trips, thinking_request, tool_request,
};
use crate::raw_capture::capture_terminal;
use crate::raw_capture_suites::json_contains_string;
use crate::support::Observed;

fn probe_request() -> CompletionRequest {
    CompletionRequest::new("Reply with exactly: raw stream capture probe").max_tokens(32)
}

async fn streamed_body(
    client: AnthropicModels,
    model: &str,
    request: CompletionRequest,
    sink: Observed<(Vec<Item<StreamEvent>>, CompletionResponse)>,
) {
    let mut stream = client.completion(model).stream(request).expect("stream");
    let mut items = Vec::new();
    while let Some(item) = stream.next().await {
        items.push(item.expect("stream item"));
    }
    let terminal = stream.finish().await.expect("terminal response");
    sink.put((items, terminal));
}

struct RecordedStream {
    response_id: Option<String>,
    model: Option<String>,
    stop_reason: Option<String>,
    stop_sequence: Option<String>,
    output_tokens: u64,
    input_tokens: u64,
    request_id: Option<String>,
    frame_types: Vec<String>,
}

fn recorded_frames(scenario: &str) -> Vec<Value> {
    crate::cassettes::recorded_sse_json_frames("anthropic", scenario)
}

fn recorded_stream(scenario: &str) -> RecordedStream {
    let frames = recorded_frames(scenario);
    let start = frames
        .iter()
        .find(|f| f["type"] == "message_start")
        .expect("message_start");
    let delta = frames
        .iter()
        .find(|f| f["type"] == "message_delta")
        .expect("message_delta");
    let request_ids = recorded_request_id_headers(scenario);
    assert_eq!(request_ids.len(), 1);
    RecordedStream {
        response_id: start["message"]["id"].as_str().map(str::to_string),
        model: start["message"]["model"].as_str().map(str::to_string),
        stop_reason: delta["delta"]["stop_reason"].as_str().map(str::to_string),
        stop_sequence: delta["delta"]["stop_sequence"].as_str().map(str::to_string),
        output_tokens: delta["usage"]["output_tokens"]
            .as_u64()
            .expect("output_tokens"),
        input_tokens: delta["usage"]["input_tokens"]
            .as_u64()
            .expect("input_tokens"),
        request_id: request_ids[0].clone(),
        frame_types: frames
            .iter()
            .filter_map(|f| f["type"].as_str().map(str::to_string))
            .collect(),
    }
}

fn assert_terminal_matches_fixture(
    scenario: &str,
    terminal: &CompletionResponse,
    rec: &RecordedStream,
) {
    assert!(
        rec.response_id
            .as_deref()
            .is_some_and(|id| id.starts_with("msg_"))
    );
    assert!(rec.request_id.is_some());
    assert_ids_match_recording(
        &[terminal.response_id().map(str::to_owned)],
        std::slice::from_ref(&rec.response_id),
        scenario,
    );
    assert_ids_match_recording(
        std::slice::from_ref(&terminal.provider_request_id),
        std::slice::from_ref(&rec.request_id),
        scenario,
    );
    assert_eq!(terminal.model(), rec.model.as_deref());
    assert_eq!(terminal.usage.input_tokens, Some(rec.input_tokens));
    assert_eq!(terminal.usage.output_tokens, Some(rec.output_tokens));
    assert_eq!(terminal.provider(), "anthropic");
}

#[tokio::test]
async fn terminal_raw_round_trips_into_provider_type() {
    const SCENARIO: &str = "raw_stream_capture_matrix/terminal_raw_round_trips_into_provider_type";
    let sink = Observed::default();
    with_anthropic_cassette(
        "raw_stream_capture_matrix/terminal_raw_round_trips_into_provider_type",
        {
            let sink = sink.clone();
            move |c| async move {
                capture_terminal(
                    c.completion(anthropic::completion::CLAUDE_HAIKU_4_5),
                    probe_request(),
                    sink,
                )
                .await
                .expect("stream");
            }
        },
    )
    .await;
    let terminal = sink.take();
    let raw = assert_raw_round_trips(&terminal.raw);
    let mut keys: Vec<&str> = raw
        .as_object()
        .expect("obj")
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        [
            "container",
            "content",
            "id",
            "model",
            "role",
            "stop_details",
            "stop_reason",
            "stop_sequence",
            "type",
            "usage"
        ]
    );
    for frame_key in [
        "content_block_delta",
        "content_block_start",
        "delta",
        "index",
    ] {
        assert!(raw.get(frame_key).is_none());
    }
    let rec_text: String = recorded_frames(SCENARIO)
        .iter()
        .filter(|f| f["delta"]["type"] == "text_delta")
        .filter_map(|f| f["delta"]["text"].as_str())
        .collect();
    assert_eq!(
        raw["content"],
        json!([{ "type": "text", "text": rec_text }])
    );
    let rec = recorded_stream(SCENARIO);
    assert!(rec.frame_types.iter().any(|k| k == "content_block_delta"));
    assert_ids_match_recording(
        &[raw["id"].as_str().map(str::to_string)],
        std::slice::from_ref(&rec.response_id),
        SCENARIO,
    );
    assert!(raw.get("provider_request_id").is_none());
    assert_ids_match_recording(
        std::slice::from_ref(&terminal.provider_request_id),
        std::slice::from_ref(&rec.request_id),
        SCENARIO,
    );
    assert_eq!(raw["model"].as_str(), rec.model.as_deref());
    assert_eq!(raw["stop_reason"].as_str(), rec.stop_reason.as_deref());
    assert_eq!(rec.stop_reason.as_deref(), Some("end_turn"));
    assert_eq!(raw["usage"]["output_tokens"], json!(rec.output_tokens));
    assert_eq!(raw["usage"]["input_tokens"], json!(rec.input_tokens));
    assert_eq!(terminal.finish_reason(), Some(FinishReason::Stop));
    assert_terminal_matches_fixture(SCENARIO, &terminal, &rec);
}

#[tokio::test]
async fn raw_exposes_stop_sequence() {
    const SCENARIO: &str = "raw_stream_capture_matrix/raw_exposes_stop_sequence";
    let sink = Observed::default();
    with_anthropic_cassette("raw_stream_capture_matrix/raw_exposes_stop_sequence", {
        let sink = sink.clone();
        move |c| async move {
            let req = CompletionRequest::new(IMMEDIATE_PROMPT)
                .max_tokens(32)
                .additional_params(json!({ "stop_sequences": ["alpha"] }));
            capture_terminal(
                c.completion(anthropic::completion::CLAUDE_HAIKU_4_5),
                req,
                sink,
            )
            .await
            .expect("stream");
        }
    })
    .await;
    let terminal = sink.take();
    let raw = assert_raw_round_trips(&terminal.raw);
    let rec = recorded_stream(SCENARIO);
    assert_eq!(rec.stop_reason.as_deref(), Some("stop_sequence"));
    assert_eq!(rec.stop_sequence.as_deref(), Some("alpha"));
    assert_eq!(terminal.finish_reason(), Some(FinishReason::Stop));
    let norm = canonical_without_raw(terminal.clone());
    let obj = norm.as_object().expect("obj");
    assert!(!obj.contains_key("stop_sequence") && !obj.contains_key("stop_reason"));
    assert_eq!(raw["stop_reason"], "stop_sequence");
    assert_eq!(raw["stop_sequence"], "alpha");
    assert_terminal_matches_fixture(SCENARIO, &terminal, &rec);
}

#[tokio::test]
async fn normalized_terminal_matches_raw_renormalized() {
    const SCENARIO: &str = "raw_stream_capture_matrix/normalized_terminal_matches_raw_renormalized";
    let sink = Observed::default();
    with_anthropic_cassette(
        "raw_stream_capture_matrix/normalized_terminal_matches_raw_renormalized",
        {
            let sink = sink.clone();
            move |c| async move {
                capture_terminal(
                    c.completion(anthropic::completion::CLAUDE_HAIKU_4_5),
                    probe_request(),
                    sink,
                )
                .await
                .expect("stream");
            }
        },
    )
    .await;
    let terminal = sink.take();
    assert!(!terminal.raw.is_null());
    assert_eq!(terminal.raw["id"].as_str(), terminal.response_id());
    assert_eq!(terminal.raw["model"].as_str(), terminal.model());
    assert_eq!(
        terminal.raw["usage"]["input_tokens"].as_u64(),
        terminal.usage.input_tokens
    );
    let rec = recorded_stream(SCENARIO);
    assert_eq!(rec.stop_reason.as_deref(), Some("end_turn"));
    assert_eq!(terminal.finish_reason(), Some(FinishReason::Stop));
    assert_terminal_matches_fixture(SCENARIO, &terminal, &rec);
}

#[tokio::test]
async fn terminal_raw_round_trips_for_thinking_stream() {
    const SCENARIO: &str = "raw_stream_capture_matrix/terminal_raw_round_trips_for_thinking_stream";
    let sink = Observed::default();
    with_anthropic_cassette(
        "raw_stream_capture_matrix/terminal_raw_round_trips_for_thinking_stream",
        {
            let sink = sink.clone();
            move |c| {
                streamed_body(
                    c,
                    anthropic::completion::CLAUDE_SONNET_4_6,
                    thinking_request(),
                    sink,
                )
            }
        },
    )
    .await;
    let (items, terminal) = sink.take();
    let raw = assert_raw_round_trips(&terminal.raw);
    let frames = recorded_frames(SCENARIO);
    assert!(frames.iter().any(|f| f["type"] == "content_block_start" && f["content_block"]["type"] == "thinking"));
    let rec_text: String = frames
        .iter()
        .filter(|f| f["type"] == "content_block_delta" && f["delta"]["type"] == "thinking_delta")
        .filter_map(|f| f["delta"]["thinking"].as_str())
        .collect();
    assert!(!rec_text.is_empty());
    let rec_sig = frames
        .iter()
        .find(|f| f["type"] == "content_block_delta" && f["delta"]["type"] == "signature_delta")
        .and_then(|f| f["delta"]["signature"].as_str())
        .map(str::to_string);
    assert!(rec_sig.as_deref().is_some_and(|s| !s.is_empty()));
    let rec = recorded_stream(SCENARIO);
    let rec_tokens = frames
        .iter()
        .find(|f| f["type"] == "message_delta")
        .and_then(|f| f["usage"]["output_tokens_details"]["thinking_tokens"].as_u64())
        .expect("thinking_tokens");
    assert!(rec_tokens > 0);
    assert_eq!(rec.stop_reason.as_deref(), Some("end_turn"));

    assert_eq!(raw["content"][0]["type"], "thinking");
    assert_eq!(raw["content"][0]["thinking"], json!(rec_text));
    assert_eq!(raw["content"][0]["signature"].as_str(), rec_sig.as_deref());
    assert_eq!(
        raw["usage"]["output_tokens_details"]["thinking_tokens"],
        json!(rec_tokens)
    );
    assert_eq!(raw["stop_reason"], "end_turn");
    assert_eq!(terminal.finish_reason(), Some(FinishReason::Stop));
    assert_eq!(terminal.usage.reasoning_tokens, Some(rec_tokens));
    let norm = canonical_without_raw(terminal.clone());
    assert!(
        !json_contains_string(&norm, "thinking")
            && !json_contains_string(&norm, "thinking_tokens")
            && !json_contains_string(&norm, "output_tokens_details")
    );
    assert_terminal_matches_fixture(SCENARIO, &terminal, &rec);
    let streamed_reasoning: String = items
        .iter()
        .filter_map(|i| match i {
            Item::Event(StreamEvent::End {
                content: AssistantContent::Reasoning(r),
                ..
            }) => Some(r.text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(streamed_reasoning, rec_text);
}

#[tokio::test]
async fn terminal_raw_round_trips_for_tool_use_stream() {
    const SCENARIO: &str = "raw_stream_capture_matrix/terminal_raw_round_trips_for_tool_use_stream";
    let sink = Observed::default();
    with_anthropic_cassette(
        "raw_stream_capture_matrix/terminal_raw_round_trips_for_tool_use_stream",
        {
            let sink = sink.clone();
            move |c| {
                streamed_body(
                    c,
                    anthropic::completion::CLAUDE_HAIKU_4_5,
                    tool_request(),
                    sink,
                )
            }
        },
    )
    .await;
    let (items, terminal) = sink.take();
    let raw = assert_raw_round_trips(&terminal.raw);
    let frames = recorded_frames(SCENARIO);
    let rec_tool = frames
        .iter()
        .find(|f| f["type"] == "content_block_start" && f["content_block"]["type"] == "tool_use")
        .map(|f| &f["content_block"])
        .expect("tool_use");
    assert_eq!(rec_tool["name"], "get_weather");
    let rec_id = rec_tool["id"].as_str().map(str::to_string);
    assert!(rec_id.as_deref().is_some_and(|id| id.starts_with("toolu_")));
    let rec_input: Value = serde_json::from_str(
        &frames
            .iter()
            .filter(|f| {
                f["type"] == "content_block_delta" && f["delta"]["type"] == "input_json_delta"
            })
            .filter_map(|f| f["delta"]["partial_json"].as_str())
            .collect::<String>(),
    )
    .expect("input_json_delta JSON");
    assert!(rec_input["city"].is_string());
    let rec = recorded_stream(SCENARIO);
    assert_eq!(rec.stop_reason.as_deref(), Some("tool_use"));

    assert_eq!(raw["content"][0]["type"], "tool_use");
    assert_eq!(raw["content"][0]["name"], "get_weather");
    assert_eq!(raw["content"][0]["input"], rec_input);
    assert_ids_match_recording(
        &[raw["content"][0]["id"].as_str().map(str::to_string)],
        std::slice::from_ref(&rec_id),
        SCENARIO,
    );
    assert_eq!(raw["stop_reason"], "tool_use");
    assert_eq!(terminal.finish_reason(), Some(FinishReason::ToolCalls));
    let norm = canonical_without_raw(terminal.clone());
    assert!(
        !json_contains_string(&norm, "tool_use") && !json_contains_string(&norm, "stop_reason")
    );
    assert_terminal_matches_fixture(SCENARIO, &terminal, &rec);

    let streamed_calls: Vec<_> = items
        .iter()
        .filter_map(|i| match i {
            Item::Event(StreamEvent::End {
                content: AssistantContent::ToolCall(tc),
                ..
            }) => Some(tc),
            _ => None,
        })
        .collect();
    assert_eq!(streamed_calls.len(), 1);
    assert_eq!(streamed_calls[0].function.name, "get_weather");
    assert_eq!(streamed_calls[0].function.arguments_value(), rec_input);
    assert_ids_match_recording(
        &[streamed_calls[0]
            .id
            .provider()
            .as_ref()
            .map(|p| p.as_str().to_owned())],
        std::slice::from_ref(&rec_id),
        SCENARIO,
    );
}
