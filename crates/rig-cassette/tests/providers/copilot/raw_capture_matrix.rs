//! Matrix for raw response capture on both Copilot blocking routes.

use rig::providers::copilot;
use rig::providers::openai::wire::OpenAiWire;

use crate::cassettes::recorded_json_turn;
use crate::copilot::with_copilot_cassette_result;
use crate::raw_capture::{assert_normalized_lacks, capture_completion, chat, responses};
use crate::raw_capture_suites::{
    assert_is_reply_document, assert_recorded_chat_body, assert_recorded_responses_body,
    assert_responses_raw_exposes_envelope, pong_request,
};
use crate::support::{Observed, assert_wire_value_matches, normalized_without_raw};

const PROVIDER: &str = "copilot";

#[tokio::test]
#[ignore = "unrecorded (no COPILOT credentials in this environment)"]
async fn chat_raw_round_trips_provider_type() {
    let scenario = "raw_capture_matrix/chat_raw_round_trips_provider_type";
    let obs = Observed::default();
    with_copilot_cassette_result(
        "raw_capture_matrix/chat_raw_round_trips_provider_type",
        |client| {
            let model = client.completion(copilot::GPT_4O);
            assert!(matches!(model.wire, OpenAiWire::Chat(_)));
            capture_completion(model, pong_request(64), obs.clone())
        },
    )
    .await
    .expect("chat_raw_round_trips_provider_type");
    let response = obs.take();
    assert!(response.raw.get("api").is_none());
    assert!(response.raw.get("copilot_usage").is_some());
    assert_eq!(response.provider(), PROVIDER);
    assert!(!response.choice.is_empty());
    let (_, body) = recorded_json_turn(PROVIDER, scenario);
    assert_recorded_chat_body(&body, scenario, true);
    assert_is_reply_document(&response.raw, &body, scenario);
    assert_eq!(response.raw.get("copilot_usage"), body.get("copilot_usage"));
}

#[tokio::test]
#[ignore = "unrecorded (no COPILOT credentials in this environment)"]
async fn chat_raw_exposes_system_fingerprint() {
    let scenario = "raw_capture_matrix/chat_raw_exposes_system_fingerprint";
    let obs = Observed::default();
    with_copilot_cassette_result(
        "raw_capture_matrix/chat_raw_exposes_system_fingerprint",
        |client| {
            capture_completion(
                client.completion(copilot::GPT_4O),
                pong_request(64),
                obs.clone(),
            )
        },
    )
    .await
    .expect("chat_raw_exposes_system_fingerprint");
    let response = obs.take();
    assert_normalized_lacks(
        &normalized_without_raw(response.clone()),
        &["system_fingerprint"],
    );
    let (_, body) = recorded_json_turn(PROVIDER, scenario);
    assert_recorded_chat_body(&body, scenario, true);
    assert_wire_value_matches(&response.raw, &body, "system_fingerprint");
    assert_eq!(response.raw["model"], body["model"]);
    assert!(response.raw["system_fingerprint"].is_string());
}

#[tokio::test]
#[ignore = "unrecorded (no COPILOT credentials in this environment)"]
async fn chat_normalized_fields_equal_raw_renormalized() {
    let scenario = "raw_capture_matrix/chat_normalized_fields_equal_raw_renormalized";
    let obs = Observed::default();
    with_copilot_cassette_result(
        "raw_capture_matrix/chat_normalized_fields_equal_raw_renormalized",
        |client| {
            capture_completion(
                client.completion(copilot::GPT_4O),
                pong_request(64),
                obs.clone(),
            )
        },
    )
    .await
    .expect("chat_normalized_fields_equal_raw_renormalized");
    let response = obs.take();
    chat::assert_native_matches_normalized(&response, &response.raw, "typed view of raw");
    assert_eq!(response.provider(), PROVIDER);
    assert_eq!(response.response_id(), response.raw["id"].as_str());
    assert!(response.raw["usage"]["completion_tokens"].is_u64());
    assert!(!response.choice.is_empty());
    let (_, body) = recorded_json_turn(PROVIDER, scenario);
    assert_recorded_chat_body(&body, scenario, true);
    chat::assert_reproduces_body(&response, PROVIDER, &body, "the recorded body");
}

#[tokio::test]
#[ignore = "unrecorded (no COPILOT credentials in this environment)"]
async fn responses_raw_round_trips_provider_type() {
    let scenario = "raw_capture_matrix/responses_raw_round_trips_provider_type";
    let obs = Observed::default();
    with_copilot_cassette_result(
        "raw_capture_matrix/responses_raw_round_trips_provider_type",
        |client| {
            let model = client.completion(copilot::GPT_5_3_CODEX);
            assert!(matches!(model.wire, OpenAiWire::Responses(_)));
            capture_completion(model, pong_request(64), obs.clone())
        },
    )
    .await
    .expect("responses_raw_round_trips_provider_type");
    let response = obs.take();
    assert!(response.raw.get("api").is_none());
    assert!(response.raw.is_object());
    assert!(response.raw.get("provider_request_id").is_none());
    assert_eq!(response.provider(), PROVIDER);
    assert!(!response.choice.is_empty());
    let (_, body) = recorded_json_turn(PROVIDER, scenario);
    assert_recorded_responses_body(&body, scenario);
    assert_is_reply_document(&response.raw, &body, scenario);
}

#[tokio::test]
#[ignore = "unrecorded (no COPILOT credentials in this environment)"]
async fn responses_raw_exposes_envelope() {
    let scenario = "raw_capture_matrix/responses_raw_exposes_envelope";
    let obs = Observed::default();
    with_copilot_cassette_result(
        "raw_capture_matrix/responses_raw_exposes_envelope",
        |client| {
            capture_completion(
                client.completion(copilot::GPT_5_3_CODEX),
                pong_request(64),
                obs.clone(),
            )
        },
    )
    .await
    .expect("responses_raw_exposes_envelope");
    let (_, body) = recorded_json_turn(PROVIDER, scenario);
    assert_recorded_responses_body(&body, scenario);
    assert_responses_raw_exposes_envelope(obs.take(), &body, &["created_at"], scenario);
}

#[tokio::test]
#[ignore = "unrecorded (no COPILOT credentials in this environment)"]
async fn responses_normalized_fields_equal_raw_renormalized() {
    let scenario = "raw_capture_matrix/responses_normalized_fields_equal_raw_renormalized";
    let obs = Observed::default();
    with_copilot_cassette_result(
        "raw_capture_matrix/responses_normalized_fields_equal_raw_renormalized",
        |client| {
            capture_completion(
                client.completion(copilot::GPT_5_3_CODEX),
                pong_request(64),
                obs.clone(),
            )
        },
    )
    .await
    .expect("responses_normalized_fields_equal_raw_renormalized");
    let response = obs.take();
    responses::assert_native_matches_normalized(&response, &response.raw, "native view of raw");
    assert_eq!(response.provider(), PROVIDER);
    assert_eq!(response.response_id(), response.raw["id"].as_str());
    assert!(!response.choice.is_empty());
    let (_, body) = recorded_json_turn(PROVIDER, scenario);
    assert_recorded_responses_body(&body, scenario);
    responses::assert_reproduces_body(&response, PROVIDER, &body, "the recorded body");
}
