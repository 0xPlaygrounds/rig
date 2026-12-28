//! Parity between ChatGPT's normalized response and its captured Responses envelope.

use rig::completion::{CompletionRequest, FinishReason};
use rig::message::AssistantContent;
use serde_json::json;

use super::super::support::with_chatgpt_cassette;
use super::GPT_5_4;
use crate::raw_capture::{assert_no_request_id, capture_completion, responses};
use crate::raw_capture_suites::{
    assert_response_id_prefix_in_record, pong_request, recorded_responses_completed_frames,
    weather_tool, wire_message_id,
};
use crate::support::{Observed, assert_matches_recorded_token};

const PROVIDER: &str = "chatgpt";

#[tokio::test]
#[ignore = "unrecorded (no CHATGPT credentials in this environment)"]
async fn raw_normalize_reproduces_completion() {
    let scenario = "raw_completion_parity_matrix/raw_normalize_reproduces_completion";
    let obs = Observed::default();
    let sink = obs.clone();
    with_chatgpt_cassette(
        "raw_completion_parity_matrix/raw_normalize_reproduces_completion",
        |client| async move {
            capture_completion(client.completion(GPT_5_4), pong_request(64), sink)
                .await
                .expect("completion should succeed");
        },
    )
    .await;
    let response = obs.take();
    assert!(
        response.raw["output"]
            .as_array()
            .is_some_and(|a| !a.is_empty())
    );
    assert_eq!(response.finish_reason(), Some(FinishReason::Stop));
    assert_eq!(response.raw["status"], "completed");
    assert!(
        response
            .choice
            .iter()
            .any(|c| matches!(c, AssistantContent::Text(_)))
    );
    let terminals = recorded_responses_completed_frames(PROVIDER, scenario);
    assert_eq!(terminals.len(), 1);
    responses::assert_reproduces_body(&response, PROVIDER, &terminals[0], "terminal envelope");
    assert_no_request_id(response.provider_request_id.as_deref(), PROVIDER);
    assert_response_id_prefix_in_record(&response, "resp_");
}

#[tokio::test]
#[ignore = "unrecorded (no CHATGPT credentials in this environment)"]
async fn raw_normalize_reproduces_completion_with_tool_call() {
    let scenario =
        "raw_completion_parity_matrix/raw_normalize_reproduces_completion_with_tool_call";
    let obs = Observed::default();
    let sink = obs.clone();
    with_chatgpt_cassette(
        "raw_completion_parity_matrix/raw_normalize_reproduces_completion_with_tool_call",
        |client| async move {
            let req = CompletionRequest::new("Use the get_weather tool for the city Lisbon.")
                .tool(weather_tool())
                .max_tokens(128);
            capture_completion(client.completion(GPT_5_4), req, sink)
                .await
                .expect("completion should succeed");
        },
    )
    .await;
    let response = obs.take();
    assert_eq!(response.finish_reason(), Some(FinishReason::ToolCalls));
    assert!(response.choice.iter().any(|c| matches!(
        c,
        AssistantContent::ToolCall(call) if call.function.name == "get_weather"
    )));
    assert!(response.raw["output"].as_array().is_some_and(|items| {
        items
            .iter()
            .any(|i| i["type"] == "function_call" && i["name"] == "get_weather")
    }));
    let terminals = recorded_responses_completed_frames(PROVIDER, scenario);
    assert_eq!(terminals.len(), 1);
    let wire = &terminals[0];
    assert!(
        wire["output"]
            .as_array()
            .is_some_and(|items| items.iter().any(|i| i["type"] == "function_call"))
    );
    assert_eq!(response.provider(), PROVIDER);
    assert_eq!(response.model(), wire["model"].as_str());
    let u = &wire["usage"];
    assert!(u.is_object());
    assert_eq!(
        (
            response.usage.input_tokens,
            response.usage.output_tokens,
            response.usage.total_tokens
        ),
        (
            u["input_tokens"].as_u64(),
            u["output_tokens"].as_u64(),
            u["total_tokens"].as_u64()
        ),
    );
    assert_no_request_id(response.provider_request_id.as_deref(), PROVIDER);
    assert_matches_recorded_token(response.response_id(), wire["id"].as_str(), "response id");
    assert_matches_recorded_token(
        response.response_id(),
        wire_message_id(wire).as_deref(),
        "message id",
    );
    assert_response_id_prefix_in_record(&response, "resp_");
}

#[tokio::test]
#[ignore = "unrecorded (no CHATGPT credentials in this environment)"]
async fn empty_output_fallback_still_carries_raw() {
    let scenario = "raw_completion_parity_matrix/empty_output_fallback_still_carries_raw";
    let obs = Observed::default();
    let sink = obs.clone();
    with_chatgpt_cassette(
        "raw_completion_parity_matrix/empty_output_fallback_still_carries_raw",
        |client| async move {
            capture_completion(client.completion(GPT_5_4), pong_request(64), sink)
                .await
                .expect("fallback rebuilds response from event stream");
        },
    )
    .await;
    let response = obs.take();
    assert!(!response.choice.is_empty());
    assert_eq!(response.raw["output"], json!([]));
    assert_eq!(response.raw["status"], "completed");
    let terminals = recorded_responses_completed_frames(PROVIDER, scenario);
    assert_eq!(terminals[0]["output"], json!([]));
}
