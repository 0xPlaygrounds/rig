//! Matrix for raw provider response capture on Anthropic's blocking path.

use rig::completion::{
    CompletionRequest, CompletionResponse as RigCompletionResponse, FinishReason,
};
use rig::message::{AssistantContent, ToolChoice};
use rig::providers::anthropic;
use rig::providers::anthropic::extension::reply;
use rig::providers::minimax::extension::reply as minimax;
use serde_json::{Value, json};

use super::super::support::{
    assert_ids_match_recording, canonical_without_raw, recorded_request_id_headers,
    with_anthropic_cassette,
};
use crate::raw_capture::capture_completion;
use crate::raw_capture_suites::{json_contains_string, weather_tool};
use crate::support::{Observed, assistant_text};

pub(super) const IMMEDIATE_PROMPT: &str =
    "Reply with exactly this one word and nothing else: alpha";

fn probe_request() -> CompletionRequest {
    CompletionRequest::new("Reply with exactly: raw capture probe").max_tokens(32)
}

pub(super) fn thinking_request() -> CompletionRequest {
    CompletionRequest::new("What is 17 * 23? Reply with just the number.")
        .max_tokens(2048)
        .additional_params(json!({ "thinking": { "type": "enabled", "budget_tokens": 1024 } }))
}

pub(super) fn tool_request() -> CompletionRequest {
    CompletionRequest::new("What is the weather in Paris right now?")
        .max_tokens(256)
        .tool(weather_tool())
        .tool_choice(ToolChoice::Required)
}

pub(super) fn assert_raw_round_trips(raw: &Value) -> &Value {
    assert!(!raw.is_null(), "every response carries `raw`");
    assert_eq!(raw["type"], "message", "`raw` keeps envelope field");
    raw
}

fn blocks<'a>(raw: &'a Value, kind: &'a str) -> impl Iterator<Item = &'a Value> {
    raw["content"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(move |b| b["type"] == kind)
}

fn assert_identity_matches_fixture(scenario: &str, response: &RigCompletionResponse) -> Value {
    let body = crate::cassettes::recorded_json_response("anthropic", scenario);
    assert!(body["id"].as_str().is_some_and(|id| id.starts_with("msg_")));
    let identity = response.identity();
    assert_ids_match_recording(
        std::slice::from_ref(&identity.response_id),
        &[body["id"].as_str().map(str::to_string)],
        scenario,
    );
    let request_ids = recorded_request_id_headers(scenario);
    assert_eq!(request_ids.len(), 1, "{scenario}: one recorded interaction");
    assert!(
        request_ids[0].is_some(),
        "{scenario}: recorded request-id header"
    );
    assert_ids_match_recording(
        std::slice::from_ref(&identity.provider_request_id),
        &request_ids,
        scenario,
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
    body
}

fn assert_matches_fixture(scenario: &str, response: &RigCompletionResponse) {
    let body = assert_identity_matches_fixture(scenario, response);
    let recorded_text: String = blocks(&body, "text")
        .filter_map(|b| b["text"].as_str())
        .collect();
    assert_eq!(assistant_text(&response.choice), recorded_text);
    assert_eq!(response.provider(), "anthropic");
}

#[tokio::test]
async fn raw_round_trips_into_provider_type() {
    const SCENARIO: &str = "raw_capture_matrix/raw_round_trips_into_provider_type";
    let sink = Observed::default();
    with_anthropic_cassette("raw_capture_matrix/raw_round_trips_into_provider_type", {
        let sink = sink.clone();
        move |c| async move {
            capture_completion(
                c.completion(anthropic::completion::CLAUDE_HAIKU_4_5),
                probe_request(),
                sink,
            )
            .await
            .expect("completion");
        }
    })
    .await;
    let response = sink.take();
    let typed = assert_raw_round_trips(&response.raw);
    assert!(blocks(typed, "text").any(|b| b["text"].as_str().is_some_and(|t| !t.is_empty())));
    let body = crate::cassettes::recorded_json_response("anthropic", SCENARIO);
    assert_ids_match_recording(
        &[response.raw["id"].as_str().map(str::to_string)],
        &[body["id"].as_str().map(str::to_string)],
        SCENARIO,
    );
    crate::support::assert_matches_recorded_document(&response.raw, &body, &[], SCENARIO);
    assert!(response.raw.get("provider_request_id").is_none());
    assert!(response.identity().provider_request_id.is_some());
    assert_matches_fixture(SCENARIO, &response);
}

#[tokio::test]
async fn raw_exposes_stop_sequence() {
    const SCENARIO: &str = "raw_capture_matrix/raw_exposes_stop_sequence";
    let sink = Observed::default();
    with_anthropic_cassette("raw_capture_matrix/raw_exposes_stop_sequence", {
        let sink = sink.clone();
        move |c| async move {
            let req = CompletionRequest::new(IMMEDIATE_PROMPT)
                .max_tokens(32)
                .additional_params(json!({ "stop_sequences": ["alpha"] }));
            capture_completion(
                c.completion(anthropic::completion::CLAUDE_HAIKU_4_5),
                req,
                sink,
            )
            .await
            .expect("stop-sequence completion");
        }
    })
    .await;
    let response = sink.take();
    let body = crate::cassettes::recorded_json_response("anthropic", SCENARIO);
    assert_eq!(body["stop_reason"], "stop_sequence");
    assert_eq!(body["stop_sequence"], "alpha");
    assert!(!response.raw.is_null());
    assert_eq!(response.finish_reason(), Some(FinishReason::Stop));
    assert!(
        !canonical_without_raw(response.clone())
            .as_object()
            .expect("obj")
            .contains_key("stop_sequence")
    );
    assert_eq!(response.raw["stop_sequence"], "alpha");
    assert_eq!(response.raw["stop_reason"], "stop_sequence");
    assert_eq!(
        response
            .extra(reply::STOP_REASON)
            .expect("stop_reason")
            .as_deref(),
        Some("stop_sequence")
    );
    assert_eq!(
        response
            .extra(reply::STOP_SEQUENCE)
            .expect("stop_seq")
            .as_deref(),
        Some("alpha")
    );
    assert_eq!(response.extra(reply::STOP_DETAILS).ok().flatten(), None);
    assert_eq!(
        response
            .extra(reply::SERVICE_TIER)
            .expect("tier")
            .as_deref(),
        Some("standard")
    );
    assert_eq!(
        response
            .extra(reply::INFERENCE_GEO)
            .expect("geo")
            .as_deref(),
        Some("not_available")
    );
    assert_eq!(
        response
            .extra(reply::CACHE_CREATION)
            .ok()
            .flatten()
            .map(|c| (c.ephemeral_5m_input_tokens, c.ephemeral_1h_input_tokens)),
        Some((0, 0))
    );
    assert!(matches!(response.extra(minimax::STOP_REASON), Ok(None)));
}

#[tokio::test]
async fn normalized_fields_match_raw_renormalized() {
    const SCENARIO: &str = "raw_capture_matrix/normalized_fields_match_raw_renormalized";
    let sink = Observed::default();
    with_anthropic_cassette(
        "raw_capture_matrix/normalized_fields_match_raw_renormalized",
        {
            let sink = sink.clone();
            move |c| async move {
                capture_completion(
                    c.completion(anthropic::completion::CLAUDE_HAIKU_4_5),
                    probe_request(),
                    sink,
                )
                .await
                .expect("completion");
            }
        },
    )
    .await;
    let response = sink.take();
    let typed = assert_raw_round_trips(&response.raw);
    assert_eq!(
        typed["id"].as_str(),
        response.identity().response_id.as_deref()
    );
    assert_eq!(typed["stop_reason"], "end_turn");
    assert_eq!(response.finish_reason(), Some(FinishReason::Stop));
    assert_eq!(typed["model"].as_str(), response.model());
    assert_eq!(
        typed["usage"]["input_tokens"].as_u64(),
        response.usage.input_tokens
    );
    assert_eq!(
        typed["usage"]["output_tokens"].as_u64(),
        response.usage.output_tokens
    );
    let provider_text: String = blocks(typed, "text")
        .filter_map(|b| b["text"].as_str())
        .collect();
    assert_eq!(assistant_text(&response.choice), provider_text);
    assert_matches_fixture(SCENARIO, &response);
}

#[tokio::test]
async fn raw_exposes_thinking_block_and_signature() {
    const SCENARIO: &str = "raw_capture_matrix/raw_exposes_thinking_block_and_signature";
    let sink = Observed::default();
    with_anthropic_cassette(
        "raw_capture_matrix/raw_exposes_thinking_block_and_signature",
        {
            let sink = sink.clone();
            move |c| async move {
                capture_completion(
                    c.completion(anthropic::completion::CLAUDE_SONNET_4_6),
                    thinking_request(),
                    sink,
                )
                .await
                .expect("completion");
            }
        },
    )
    .await;
    let response = sink.take();
    let raw = assert_raw_round_trips(&response.raw);
    let body = assert_identity_matches_fixture(SCENARIO, &response);
    let rec_thinking = blocks(&body, "thinking")
        .next()
        .expect("recorded thinking block");
    let rec_text = rec_thinking["thinking"].as_str().expect("thinking text");
    let rec_sig = rec_thinking["signature"].as_str().map(str::to_string);
    assert!(rec_sig.as_deref().is_some_and(|s| !s.is_empty()));
    let rec_tokens = body["usage"]["output_tokens_details"]["thinking_tokens"]
        .as_u64()
        .expect("thinking_tokens");
    assert!(rec_tokens > 0);
    assert_eq!(body["stop_reason"], "end_turn");
    assert_eq!(response.finish_reason(), Some(FinishReason::Stop));

    let raw_thinking = blocks(raw, "thinking").next().expect("raw thinking block");
    assert_eq!(raw_thinking["thinking"], rec_text);
    assert_ids_match_recording(
        &[raw_thinking["signature"].as_str().map(str::to_string)],
        std::slice::from_ref(&rec_sig),
        SCENARIO,
    );
    assert!(
        raw_thinking["signature"]
            .as_str()
            .is_some_and(|s| !s.is_empty())
    );
    assert_eq!(
        raw["usage"]["output_tokens_details"]["thinking_tokens"],
        json!(rec_tokens)
    );

    let norm_reasoning = response
        .choice
        .iter()
        .find_map(|c| match c {
            AssistantContent::Reasoning(r) => Some(r),
            _ => None,
        })
        .expect("normalized reasoning");
    assert_eq!(norm_reasoning.text, rec_text);
    assert_eq!(
        AssistantContent::Reasoning(norm_reasoning.clone())
            .native_item()
            .map(|i| &i["signature"]),
        Some(&raw_thinking["signature"])
    );
    assert_eq!(response.usage.reasoning_tokens, Some(rec_tokens));
    let normalized = canonical_without_raw(response);
    assert!(!json_contains_string(&normalized, "thinking"));
    assert!(!json_contains_string(&normalized, "thinking_tokens"));
    assert!(json_contains_string(&normalized, "reasoning"));
}

#[tokio::test]
async fn raw_exposes_tool_use_block() {
    const SCENARIO: &str = "raw_capture_matrix/raw_exposes_tool_use_block";
    let sink = Observed::default();
    with_anthropic_cassette("raw_capture_matrix/raw_exposes_tool_use_block", {
        let sink = sink.clone();
        move |c| async move {
            capture_completion(
                c.completion(anthropic::completion::CLAUDE_HAIKU_4_5),
                tool_request(),
                sink,
            )
            .await
            .expect("completion");
        }
    })
    .await;
    let response = sink.take();
    let raw = assert_raw_round_trips(&response.raw);
    let body = assert_identity_matches_fixture(SCENARIO, &response);
    assert_eq!(body["stop_reason"], "tool_use");
    let rec_tool = blocks(&body, "tool_use").next().expect("recorded tool_use");
    assert_eq!(rec_tool["name"], "get_weather");
    assert!(rec_tool["input"]["city"].is_string());
    let rec_id = rec_tool["id"].as_str().map(str::to_string);
    assert!(rec_id.as_deref().is_some_and(|id| id.starts_with("toolu_")));

    assert_eq!(response.finish_reason(), Some(FinishReason::ToolCalls));
    assert_eq!(raw["stop_reason"], "tool_use");
    let raw_tool = blocks(raw, "tool_use").next().expect("raw tool_use");
    assert_eq!(raw_tool["name"], "get_weather");
    assert!(raw_tool["input"].is_object());
    assert_eq!(raw_tool["input"], rec_tool["input"]);
    assert_ids_match_recording(
        &[raw_tool["id"].as_str().map(str::to_string)],
        std::slice::from_ref(&rec_id),
        SCENARIO,
    );
    let norm_call = response
        .choice
        .iter()
        .find_map(|c| match c {
            AssistantContent::ToolCall(call) => Some(call),
            _ => None,
        })
        .expect("normalized tool call");
    assert_eq!(norm_call.function.name, "get_weather");
    assert_eq!(norm_call.function.arguments_value(), rec_tool["input"]);
    assert_eq!(
        norm_call.id.provider().as_ref().map(|p| p.as_str()),
        raw_tool["id"].as_str()
    );
    let normalized = canonical_without_raw(response);
    assert!(!json_contains_string(&normalized, "tool_use"));
    assert!(json_contains_string(&normalized, "toolcall"));
}
