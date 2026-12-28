//! Parity between Groq's captured reply document and normalized response.

use super::RAW_CAPTURE_MODEL;
use super::support::with_groq_cassette_result;
use crate::cassettes::recorded_response_header;
use crate::raw_capture::capture_completion;
use crate::raw_capture_suites::{assert_transport_id_is_header_only, single_word_pong_request};
use crate::support::{Observed, assert_matches_recorded_token};

#[tokio::test]
async fn the_transport_id_comes_from_the_header_not_the_body() {
    const SCENARIO: &str = "raw_completion_parity_matrix/plain_raw_completion_lacks_request_id";
    let sink = Observed::default();
    with_groq_cassette_result(
        "raw_completion_parity_matrix/plain_raw_completion_lacks_request_id",
        |client| {
            capture_completion(
                client.completion(RAW_CAPTURE_MODEL),
                single_word_pong_request(16),
                sink.clone(),
            )
        },
    )
    .await
    .expect("plain_raw_completion_lacks_request_id should replay from its cassette");

    let response = sink.take();
    let request_id = recorded_response_header("groq", SCENARIO, 0, "x-request-id")
        .expect("interaction 0 must carry x-request-id");
    assert!(!request_id.trim().is_empty());
    assert_matches_recorded_token(
        response.provider_request_id.as_deref(),
        Some(request_id.as_str()),
        "transport id from header",
    );
    assert!(response.response_id().is_some());
    assert!(response.raw.get("x-request-id").is_none());
    assert_transport_id_is_header_only(SCENARIO, &response);
    assert_matches_recorded_token(
        response.raw["x_groq"]["id"].as_str(),
        Some(request_id.as_str()),
        "Groq envelope mirrors transport id",
    );
}
