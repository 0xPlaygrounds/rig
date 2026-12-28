//! Raw provider response capture on Perplexity's blocking chat-completions path.

use rig::providers::perplexity;

use super::super::support::with_perplexity_cassette;
use crate::cassettes::recorded_json_turn;
use crate::raw_capture::{assert_no_request_id, capture_completion, chat};
use crate::raw_capture_suites::single_word_pong_request;
use crate::support::Observed;

#[tokio::test]
async fn normalized_fields_match_raw_renormalized() {
    const SCENARIO: &str = "raw_capture_matrix/normalized_fields_match_raw_renormalized";
    let observed = Observed::default();
    let sink = observed.clone();
    with_perplexity_cassette(
        "raw_capture_matrix/normalized_fields_match_raw_renormalized",
        |client| async move {
            capture_completion(
                client.completion(perplexity::SONAR),
                single_word_pong_request(16),
                sink,
            )
            .await
            .expect("the turn should succeed");
        },
    )
    .await;
    let response = observed.take();
    let (_, body) = recorded_json_turn("perplexity", SCENARIO);
    chat::assert_reproduces_body(&response, "perplexity", &body, "the recorded body");
    assert_no_request_id(response.provider_request_id.as_deref(), "Perplexity");
    chat::assert_reproduces_body(
        &response,
        "perplexity",
        &response.raw,
        "the response's own raw",
    );
}
