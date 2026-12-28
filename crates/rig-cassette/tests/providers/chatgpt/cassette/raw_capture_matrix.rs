//! Matrix for raw response capture on ChatGPT's blocking `/responses` path.

use serde_json::Value;

use super::super::support::with_chatgpt_cassette;
use super::GPT_5_4;
use crate::cassettes::CassetteMode;
use crate::raw_capture::{assert_no_request_id, capture_completion, responses};
use crate::raw_capture_suites::{
    assert_responses_raw_exposes_envelope, pong_request, recorded_responses_completed_frame,
};
use crate::support::{Observed, assert_wire_value_matches};

const PROVIDER: &str = "chatgpt";

#[tokio::test]
#[ignore = "unrecorded (no CHATGPT credentials in this environment)"]
async fn raw_round_trips_provider_type() {
    let scenario = "raw_capture_matrix/raw_round_trips_provider_type";
    let obs = Observed::default();
    let sink = obs.clone();
    with_chatgpt_cassette(
        "raw_capture_matrix/raw_round_trips_provider_type",
        |client| async move {
            capture_completion(client.completion(GPT_5_4), pong_request(64), sink)
                .await
                .expect("completion should succeed");
        },
    )
    .await;
    let response = obs.take();
    assert!(response.raw.is_object());
    assert_eq!(response.raw["model"].as_str(), response.model());
    assert_eq!(response.provider(), PROVIDER);
    assert!(!response.choice.is_empty());
    assert!(recorded_responses_completed_frame(PROVIDER, scenario, true).is_object());
}

#[tokio::test]
#[ignore = "unrecorded (no CHATGPT credentials in this environment)"]
async fn raw_exposes_response_envelope() {
    let scenario = "raw_capture_matrix/raw_exposes_response_envelope";
    let obs = Observed::default();
    let sink = obs.clone();
    with_chatgpt_cassette(
        "raw_capture_matrix/raw_exposes_response_envelope",
        |client| async move {
            capture_completion(client.completion(GPT_5_4), pong_request(64), sink)
                .await
                .expect("completion should succeed");
        },
    )
    .await;
    let terminal = recorded_responses_completed_frame(PROVIDER, scenario, true);
    assert_responses_raw_exposes_envelope(obs.take(), &terminal, &["created_at", "id"], scenario);
}

#[tokio::test]
#[ignore = "unrecorded (no CHATGPT credentials in this environment)"]
async fn normalized_fields_equal_raw_renormalized() {
    let scenario = "raw_capture_matrix/normalized_fields_equal_raw_renormalized";
    let obs = Observed::default();
    let sink = obs.clone();
    with_chatgpt_cassette(
        "raw_capture_matrix/normalized_fields_equal_raw_renormalized",
        |client| async move {
            capture_completion(client.completion(GPT_5_4), pong_request(64), sink)
                .await
                .expect("completion should succeed");
        },
    )
    .await;
    let response = obs.take();
    let mut live = response.raw.clone();
    assert_eq!(response.provider(), PROVIDER);
    responses::assert_native_matches_normalized(&response, &live, "the envelope on raw");
    assert_eq!(response.response_id(), live["id"].as_str());
    assert_eq!(
        responses::message_item_id(&response),
        live["output"]
            .as_array()
            .and_then(|items| items.iter().find(|item| item["type"] == "message"))
            .and_then(|m| m["id"].as_str()),
    );
    assert_no_request_id(response.provider_request_id.as_deref(), PROVIDER);
    assert!(!response.choice.is_empty());

    let mut from_wire = recorded_responses_completed_frame(PROVIDER, scenario, true);
    for field in ["id", "created_at"] {
        assert_wire_value_matches(&live, &from_wire, field);
        if matches!(CassetteMode::current(), CassetteMode::Record) {
            live[field] = Value::Null;
            from_wire[field] = Value::Null;
        }
    }
    assert_eq!(live, from_wire);
}
