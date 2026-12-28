//! Raw parity for OpenAI: provider-native view reproduces `Model::call`.

use rig::completion::{AssistantContent, CompletionResponse, FinishReason};
use serde_json::Value;

use super::super::support::{recorded_request_id_headers, with_openai_cassette_result};
use crate::raw_capture::{assert_contracted_request_id, capture_completion_pair};
use crate::raw_capture_suites::{assert_transport_id_is_header_only, ping_tool_request};
use crate::support::{Observed, assert_matches_recorded_token};

const PROVIDER: &str = "openai";
const MODEL: &str = "gpt-4.1-nano";

fn tool_call_names(response: &CompletionResponse) -> Vec<&str> {
    response
        .choice
        .iter()
        .filter_map(|c| match c {
            AssistantContent::ToolCall(call) => Some(call.function.name.as_str()),
            _ => None,
        })
        .collect()
}

fn assert_side_matches_fixture(
    scenario: &str,
    response: &CompletionResponse,
    body: &Value,
    recorded_request_id: &str,
) {
    assert_contracted_request_id(
        response.provider_request_id.as_deref(),
        Some(recorded_request_id),
        "x-request-id",
    );
    assert_matches_recorded_token(response.response_id(), body["id"].as_str(), scenario);
    assert!(
        response
            .response_id()
            .is_some_and(|id| id.starts_with("resp_"))
    );
    assert_eq!(response.model(), body["model"].as_str());
    assert_eq!(
        response.usage.input_tokens,
        body["usage"]["input_tokens"].as_u64()
    );
    assert_eq!(
        response.usage.output_tokens,
        body["usage"]["output_tokens"].as_u64()
    );
    assert_eq!(response.provider(), PROVIDER);
}

#[tokio::test]
async fn responses_tool_turn_parity() {
    const SCENARIO: &str = "raw_completion_parity_matrix/responses_tool_turn_parity";
    let obs = Observed::default();
    with_openai_cassette_result(
        "raw_completion_parity_matrix/responses_tool_turn_parity",
        |c| capture_completion_pair(c.openai.completion(MODEL), ping_tool_request(), obs.clone()),
    )
    .await
    .expect("responses_tool_turn_parity");

    let (typed, normalized) = obs.take();
    let headers = recorded_request_id_headers(SCENARIO);
    assert_eq!(headers.len(), 2);
    let req_ids: Vec<String> = headers
        .into_iter()
        .map(|id| id.expect("x-request-id header"))
        .collect();
    let bodies = crate::cassettes::recorded_interaction_bodies(PROVIDER, SCENARIO);
    assert_eq!(bodies[0].0, bodies[1].0);
    let first: Value = serde_json::from_str(&bodies[0].1).expect("first JSON");
    let second: Value = serde_json::from_str(&bodies[1].1).expect("second JSON");
    for body in [&first, &second] {
        assert_eq!(body["status"], "completed");
        assert!(
            body["output"]
                .as_array()
                .is_some_and(|items| { items.iter().any(|i| i["type"] == "function_call") })
        );
    }

    assert_eq!(typed.response_id(), typed.raw["id"].as_str());
    assert_eq!(typed.model(), typed.raw["model"].as_str());
    assert!(typed.raw["usage"].is_object());
    assert_eq!(
        typed.usage.input_tokens,
        typed.raw["usage"]["input_tokens"].as_u64()
    );
    assert_eq!(
        typed.usage.output_tokens,
        typed.raw["usage"]["output_tokens"].as_u64()
    );
    assert_transport_id_is_header_only(SCENARIO, &typed);

    assert_side_matches_fixture(SCENARIO, &typed, &first, &req_ids[0]);
    assert_side_matches_fixture(SCENARIO, &normalized, &second, &req_ids[1]);
    assert_eq!(tool_call_names(&typed), ["ping"]);
    assert_eq!(tool_call_names(&normalized), ["ping"]);
    assert_eq!(typed.finish_reason(), Some(FinishReason::ToolCalls));
    assert_eq!(normalized.finish_reason(), Some(FinishReason::ToolCalls));
    assert_eq!(typed.model(), normalized.model());
    assert_eq!(typed.usage, normalized.usage);
    assert_eq!(typed.provider(), normalized.provider());
    assert!(
        typed.identity().provider_request_id.is_some()
            && normalized.identity().provider_request_id.is_some()
    );
    assert!(typed.identity().response_id.is_some() && normalized.identity().response_id.is_some());
    assert_ne!(
        typed.identity().response_id,
        normalized.identity().response_id
    );
}
