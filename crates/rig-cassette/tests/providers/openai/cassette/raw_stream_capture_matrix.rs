//! Raw provider response capture on OpenAI's streaming seams.

use rig::completion::{CompletionRequest, FinishReason};
use serde_json::{Value, json};

use super::super::support::{sse_json_frames, with_openai_cassette_result};
use crate::raw_capture::{assert_normalized_lacks, capture_terminal, chat, responses};
use crate::raw_capture_suites::{ping_tool_request, pong_request, wire_message_id};
use crate::support::{Observed, assert_matches_recorded_token, normalized_without_raw};

const PROVIDER: &str = "openai";
const MODEL: &str = "gpt-4.1-nano";

fn request() -> CompletionRequest {
    pong_request(16).temperature(0.0)
}

fn chat_frames_with_terminal_usage(scenario: &str, request: &str, body: &str) -> Vec<Value> {
    let req: Value = serde_json::from_str(request).expect("recorded request JSON");
    assert_eq!(req["stream_options"]["include_usage"], true, "{scenario}");
    let frames = sse_json_frames(body);
    assert!(
        frames.last().expect("frames")["usage"].is_object(),
        "{scenario}"
    );
    frames
}

fn last_chunk_field(frames: &[Value], field: &str) -> Value {
    frames
        .iter()
        .rev()
        .find_map(|f| f.get(field).filter(|v| !v.is_null()))
        .cloned()
        .unwrap_or_else(|| panic!("no recorded frame carried `{field}`"))
}

#[tokio::test]
async fn chat_stream_raw_round_trips_typed() {
    const SCENARIO: &str = "raw_stream_capture_matrix/chat_stream_raw_round_trips_typed";
    let obs = Observed::default();
    with_openai_cassette_result(
        "raw_stream_capture_matrix/chat_stream_raw_round_trips_typed",
        |c| capture_terminal(c.openai.chat(MODEL), request(), obs.clone()),
    )
    .await
    .expect("chat_stream_raw_round_trips_typed");
    let terminal = obs.take();
    let bodies = crate::cassettes::recorded_interaction_bodies(PROVIDER, SCENARIO);
    let frames = chat_frames_with_terminal_usage(SCENARIO, &bodies[0].0, &bodies[0].1);
    assert!(!terminal.raw.is_null());
    let typed = chat::assert_terminal_round_trips(&terminal);
    assert_matches_recorded_token(
        typed["id"].as_str(),
        last_chunk_field(&frames, "id").as_str(),
        SCENARIO,
    );
    assert_eq!(
        typed["model"].as_str(),
        last_chunk_field(&frames, "model").as_str()
    );
    assert_eq!(typed["choices"][0]["finish_reason"], json!("stop"));
    let rec_usage = last_chunk_field(&frames, "usage");
    assert_eq!(
        typed["usage"]["prompt_tokens"].as_u64(),
        rec_usage["prompt_tokens"].as_u64()
    );
    assert_eq!(
        typed["usage"]["completion_tokens"].as_u64(),
        rec_usage["completion_tokens"].as_u64()
    );
}

#[tokio::test]
async fn responses_stream_raw_exposes_status() {
    const SCENARIO: &str = "raw_stream_capture_matrix/responses_stream_raw_exposes_status";
    let obs = Observed::default();
    with_openai_cassette_result(
        "raw_stream_capture_matrix/responses_stream_raw_exposes_status",
        |c| capture_terminal(c.openai.completion(MODEL), request(), obs.clone()),
    )
    .await
    .expect("responses_stream_raw_exposes_status");
    let terminal = obs.take();
    let bodies = crate::cassettes::recorded_interaction_bodies(PROVIDER, SCENARIO);
    let frames = sse_json_frames(&bodies[0].1);
    let last = frames.last().expect("recorded frames");
    assert_eq!(last["type"], "response.completed");
    let completed = &last["response"];
    assert!(completed["usage"].is_object());
    let rec_status = completed["status"].as_str().expect("status");
    let rec_msg_id = wire_message_id(completed).expect("message output item");

    assert!(!terminal.raw.is_null());
    assert_eq!(terminal.raw["status"].as_str(), Some(rec_status));
    let cap_msg_id = wire_message_id(&terminal.raw);
    assert_matches_recorded_token(cap_msg_id.as_deref(), Some(rec_msg_id.as_str()), SCENARIO);
    assert_eq!(cap_msg_id.as_deref(), responses::message_item_id(&terminal));
    assert_normalized_lacks(&normalized_without_raw(terminal), &["status"]);
}

#[tokio::test]
async fn chat_tool_call_stream_raw_round_trips_typed() {
    const SCENARIO: &str = "raw_stream_capture_matrix/chat_tool_call_stream_raw_round_trips_typed";
    let obs = Observed::default();
    with_openai_cassette_result(
        "raw_stream_capture_matrix/chat_tool_call_stream_raw_round_trips_typed",
        |c| capture_terminal(c.openai.chat(MODEL), ping_tool_request(), obs.clone()),
    )
    .await
    .expect("chat_tool_call_stream_raw_round_trips_typed");
    let terminal = obs.take();
    let bodies = crate::cassettes::recorded_interaction_bodies(PROVIDER, SCENARIO);
    let frames = chat_frames_with_terminal_usage(SCENARIO, &bodies[0].0, &bodies[0].1);
    let req: Value = serde_json::from_str(&bodies[0].0).expect("request JSON");
    assert_eq!(req["tool_choice"], "required");
    let streamed_tools: Vec<&str> = frames
        .iter()
        .filter_map(|f| f["choices"][0]["delta"]["tool_calls"].as_array())
        .flatten()
        .filter_map(|c| c["function"]["name"].as_str())
        .collect();
    assert_eq!(streamed_tools, vec!["ping"]);
    let rec_finish = frames
        .iter()
        .filter_map(|f| f["choices"][0]["finish_reason"].as_str())
        .next_back()
        .expect("finish_reason");
    assert_eq!(rec_finish, "tool_calls");

    assert!(!terminal.raw.is_null());
    let typed = chat::assert_terminal_round_trips(&terminal);
    assert_matches_recorded_token(
        typed["id"].as_str(),
        last_chunk_field(&frames, "id").as_str(),
        SCENARIO,
    );
    assert_eq!(terminal.raw["choices"][0]["finish_reason"], rec_finish);
    assert_eq!(typed["choices"][0]["finish_reason"], json!("tool_calls"));
    assert_eq!(terminal.finish_reason(), Some(FinishReason::ToolCalls));
    assert_eq!(
        typed["usage"]["prompt_tokens"].as_u64(),
        last_chunk_field(&frames, "usage")["prompt_tokens"].as_u64()
    );
}
