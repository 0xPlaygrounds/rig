//! Raw provider response capture on OpenAI's blocking seams.

use rig::completion::{CompletionRequest, CompletionResponse, FinishReason};
use rig::message::AssistantContent;
use schemars::JsonSchema;
use serde_json::Value;

use super::super::support::with_openai_cassette_result;
use crate::raw_capture::{assert_normalized_lacks, capture_completion, chat, responses};
use crate::raw_capture_suites::{
    assert_transport_id_is_header_only, ping_tool_request, pong_request,
};
use crate::support::{Observed, assert_matches_recorded_token, normalized_without_raw};

const PROVIDER: &str = "openai";
const MODEL: &str = "gpt-4.1-nano";

fn request() -> CompletionRequest {
    pong_request(16).temperature(0.0)
}

/// The structured-output schema: one required string field, so the chat
/// route maps it to `response_format: { type: "json_schema", … }`.
#[derive(Debug, serde::Deserialize, JsonSchema)]
struct Answer {
    word: String,
}

fn assert_chat_fixture_premise(
    scenario: &str,
    response: &CompletionResponse,
    body: &Value,
    wire_finish: &str,
    finish: FinishReason,
) {
    assert_eq!(body["object"], "chat.completion", "{scenario}: chat body");
    assert_eq!(body["choices"][0]["finish_reason"], wire_finish);
    assert_matches_recorded_token(response.response_id(), body["id"].as_str(), scenario);
    assert_eq!(response.finish_reason(), Some(finish));
    assert_eq!(
        response.usage.input_tokens,
        body["usage"]["prompt_tokens"].as_u64()
    );
}

#[tokio::test]
async fn chat_raw_round_trips_typed() {
    const SCENARIO: &str = "raw_capture_matrix/chat_raw_round_trips_typed";
    let obs = Observed::default();
    with_openai_cassette_result("raw_capture_matrix/chat_raw_round_trips_typed", |c| {
        capture_completion(c.openai.chat(MODEL), request(), obs.clone())
    })
    .await
    .expect("chat_raw_round_trips_typed");
    let response = obs.take();
    let body = crate::cassettes::recorded_json_response(PROVIDER, SCENARIO);
    assert_chat_fixture_premise(SCENARIO, &response, &body, "stop", FinishReason::Stop);
    let raw = &response.raw;
    assert!(!raw.is_null());
    assert_matches_recorded_token(raw["id"].as_str(), body["id"].as_str(), SCENARIO);
    assert_eq!(raw["model"].as_str(), body["model"].as_str());
    assert_eq!(
        raw["choices"][0]["finish_reason"],
        body["choices"][0]["finish_reason"]
    );
    assert_eq!(
        raw["choices"][0]["message"]["content"].as_str(),
        body["choices"][0]["message"]["content"].as_str()
    );
    assert_eq!(
        raw["usage"]["prompt_tokens"],
        body["usage"]["prompt_tokens"]
    );
    assert_eq!(
        raw["usage"]["completion_tokens"],
        body["usage"]["completion_tokens"]
    );
    chat::assert_native_matches_normalized(&response, raw, SCENARIO);
    assert_transport_id_is_header_only(SCENARIO, &response);
}

#[tokio::test]
async fn responses_raw_exposes_service_tier_and_store() {
    const SCENARIO: &str = "raw_capture_matrix/responses_raw_exposes_service_tier_and_store";
    let obs = Observed::default();
    with_openai_cassette_result(
        "raw_capture_matrix/responses_raw_exposes_service_tier_and_store",
        |c| capture_completion(c.openai.completion(MODEL), request(), obs.clone()),
    )
    .await
    .expect("responses_raw_exposes_service_tier_and_store");
    let response = obs.take();
    let body = crate::cassettes::recorded_json_response(PROVIDER, SCENARIO);
    assert_eq!(body["object"], "response");
    responses::assert_reproduces_body(&response, PROVIDER, &body, SCENARIO);
    let raw = &response.raw;
    assert!(!raw.is_null());
    assert_eq!(
        raw["service_tier"].as_str(),
        Some(body["service_tier"].as_str().expect("tier"))
    );
    assert_eq!(
        raw["store"].as_bool(),
        Some(body["store"].as_bool().expect("store"))
    );
    assert_normalized_lacks(
        &normalized_without_raw(response),
        &["service_tier", "store"],
    );
}

#[tokio::test]
async fn chat_tool_call_raw_round_trips_typed() {
    const SCENARIO: &str = "raw_capture_matrix/chat_tool_call_raw_round_trips_typed";
    let obs = Observed::default();
    with_openai_cassette_result(
        "raw_capture_matrix/chat_tool_call_raw_round_trips_typed",
        |c| capture_completion(c.openai.chat(MODEL), ping_tool_request(), obs.clone()),
    )
    .await
    .expect("chat_tool_call_raw_round_trips_typed");
    let response = obs.take();
    let body = crate::cassettes::recorded_json_response(PROVIDER, SCENARIO);
    assert_chat_fixture_premise(
        SCENARIO,
        &response,
        &body,
        "tool_calls",
        FinishReason::ToolCalls,
    );
    let req = crate::cassettes::recorded_json_request(PROVIDER, SCENARIO);
    assert_eq!(req["tool_choice"], "required");
    assert_eq!(req["tools"][0]["function"]["name"], "ping");
    let rec_calls = body["choices"][0]["message"]["tool_calls"]
        .as_array()
        .expect("tool_calls");
    assert_eq!(rec_calls.len(), 1);
    let rec_args = rec_calls[0]["function"]["arguments"]
        .as_str()
        .expect("arguments str");
    assert_eq!(rec_calls[0]["function"]["name"], "ping");

    let raw = &response.raw;
    assert!(!raw.is_null());
    let raw_calls = raw["choices"][0]["message"]["tool_calls"]
        .as_array()
        .expect("raw tool_calls");
    assert_eq!(raw_calls.len(), 1);
    let raw_args = raw_calls[0]["function"]["arguments"]
        .as_str()
        .expect("raw arguments str");
    assert_eq!(
        serde_json::from_str::<Value>(raw_args).expect("raw json"),
        serde_json::from_str::<Value>(rec_args).expect("rec json")
    );
    assert_eq!(raw_calls[0]["function"]["name"], "ping");
    assert_matches_recorded_token(
        raw_calls[0]["id"].as_str(),
        rec_calls[0]["id"].as_str(),
        SCENARIO,
    );
    assert_eq!(raw["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(
        raw["choices"][0]["finish_reason"],
        body["choices"][0]["finish_reason"]
    );
    let normalized_calls: Vec<(&str, Value)> = response
        .choice
        .iter()
        .filter_map(|c| match c {
            AssistantContent::ToolCall(call) => {
                Some((call.function.name.as_str(), call.function.arguments_value()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        normalized_calls,
        vec![(
            "ping",
            serde_json::from_str::<Value>(raw_args).expect("raw json")
        )]
    );
    assert_eq!(response.response_id(), raw["id"].as_str());
    assert_eq!(response.model(), raw["model"].as_str());
    assert!(raw["usage"].is_object());
    assert_eq!(
        response.usage.input_tokens,
        raw["usage"]["prompt_tokens"].as_u64()
    );
    assert_eq!(
        response.usage.total_tokens,
        raw["usage"]["total_tokens"].as_u64()
    );
    assert_transport_id_is_header_only(SCENARIO, &response);
}

#[tokio::test]
async fn chat_structured_output_raw_exposes_system_fingerprint() {
    const SCENARIO: &str =
        "raw_capture_matrix/chat_structured_output_raw_exposes_system_fingerprint";
    let obs = Observed::default();
    with_openai_cassette_result(
        "raw_capture_matrix/chat_structured_output_raw_exposes_system_fingerprint",
        |c| {
            let req = CompletionRequest::new("Put the single word pong in the `word` field.")
                .output_schema(schemars::schema_for!(Answer))
                .temperature(0.0)
                .max_tokens(32);
            capture_completion(c.openai.chat(MODEL), req, obs.clone())
        },
    )
    .await
    .expect("chat_structured_output_raw_exposes_system_fingerprint");
    let response = obs.take();
    let body = crate::cassettes::recorded_json_response(PROVIDER, SCENARIO);
    assert_chat_fixture_premise(SCENARIO, &response, &body, "stop", FinishReason::Stop);
    let req = crate::cassettes::recorded_json_request(PROVIDER, SCENARIO);
    assert_eq!(req["response_format"]["type"], "json_schema");
    assert_eq!(req["response_format"]["json_schema"]["name"], "Answer");
    assert_eq!(req["response_format"]["json_schema"]["strict"], true);
    let rec_fp = body["system_fingerprint"]
        .as_str()
        .expect("system_fingerprint");
    let rec_msg = body["choices"][0]["message"]
        .as_object()
        .expect("message obj");
    assert!(rec_msg.contains_key("refusal") && rec_msg["refusal"] == Value::Null);
    let rec_content = rec_msg["content"].as_str().expect("content str");
    let rec_answer: Answer = serde_json::from_str(rec_content).expect("recorded Answer");

    let raw = &response.raw;
    assert!(!raw.is_null());
    assert_eq!(raw["choices"][0]["message"]["refusal"], Value::Null);
    assert_matches_recorded_token(raw["system_fingerprint"].as_str(), Some(rec_fp), SCENARIO);
    assert_normalized_lacks(
        &normalized_without_raw(response.clone()),
        &["system_fingerprint"],
    );
    let raw_text = raw["choices"][0]["message"]["content"]
        .as_str()
        .expect("raw content");
    assert_eq!(raw_text, rec_content);
    let raw_answer: Answer = serde_json::from_str(raw_text).expect("raw Answer");
    assert_eq!(raw_answer.word, rec_answer.word);
    assert!(!raw_answer.word.trim().is_empty());
    chat::assert_native_matches_normalized(&response, raw, SCENARIO);
    assert_transport_id_is_header_only(SCENARIO, &response);
}
