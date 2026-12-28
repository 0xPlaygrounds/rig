//! Raw provider response capture on OpenRouter's blocking chat-completions path.

use super::super::DEFAULT_MODEL;
use super::super::support::with_openrouter_cassette_result;
use crate::cassettes::recorded_json_turn;
use crate::raw_capture::capture_completion;
use crate::raw_capture_suites::single_word_pong_request;
use crate::support::{Observed, assert_matches_recorded_document, assert_matches_recorded_token};

#[tokio::test]
async fn raw_reads_back_as_openrouter_type() {
    const SCENARIO: &str = "raw_capture_matrix/raw_round_trips_openrouter_type";
    let sink = Observed::default();
    with_openrouter_cassette_result(
        "raw_capture_matrix/raw_round_trips_openrouter_type",
        |client| {
            capture_completion(
                client.completion(DEFAULT_MODEL),
                single_word_pong_request(16),
                sink.clone(),
            )
        },
    )
    .await
    .expect("raw_round_trips_openrouter_type should replay from its cassette");
    let response = sink.take();
    let (_, body) = recorded_json_turn("openrouter", SCENARIO);
    assert!(body["choices"][0]["message"]["content"].is_string());

    let raw = &response.raw;
    assert_matches_recorded_token(raw["id"].as_str(), body["id"].as_str(), "raw response id");
    assert_matches_recorded_document(raw, &body, &["id"], "raw is the gateway's document");
    assert_eq!(raw["id"].as_str(), response.response_id());
    assert_eq!(raw["model"].as_str(), response.model());
    assert_eq!(raw["choices"].as_array().map(Vec::len), Some(1));
}
