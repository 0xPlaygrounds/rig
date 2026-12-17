//! Parity between Copilot's captured reply document and normalized response.

use rig::providers::copilot;
use rig::providers::openai::wire::OpenAiWire;

use crate::copilot::with_copilot_cassette_result;
use crate::raw_capture::capture_completion;
use crate::raw_capture_suites::{assert_recorded_parity_with_request_id, pong_request};
use crate::support::Observed;

#[tokio::test]
#[ignore = "unrecorded (no COPILOT credentials in this environment)"]
async fn chat_raw_with_request_id_reproduces_completion() {
    let scenario = "raw_completion_parity_matrix/chat_raw_with_request_id_reproduces_completion";
    let obs = Observed::default();
    with_copilot_cassette_result(
        "raw_completion_parity_matrix/chat_raw_with_request_id_reproduces_completion",
        |client| {
            let model = client.completion(copilot::GPT_4O);
            assert!(matches!(model.wire, OpenAiWire::Chat(_)));
            capture_completion(model, pong_request(64), obs.clone())
        },
    )
    .await
    .expect("chat_raw_with_request_id_reproduces_completion");
    assert_recorded_parity_with_request_id("copilot", "x-request-id", scenario, &obs.take(), true);
}

#[tokio::test]
#[ignore = "unrecorded (no COPILOT credentials in this environment)"]
async fn responses_raw_completion_carries_request_id() {
    let scenario = "raw_completion_parity_matrix/responses_raw_completion_carries_request_id";
    let obs = Observed::default();
    with_copilot_cassette_result(
        "raw_completion_parity_matrix/responses_raw_completion_carries_request_id",
        |client| {
            let model = client.completion(copilot::GPT_5_3_CODEX);
            assert!(matches!(model.wire, OpenAiWire::Responses(_)));
            capture_completion(model, pong_request(64), obs.clone())
        },
    )
    .await
    .expect("responses_raw_completion_carries_request_id");
    assert_recorded_parity_with_request_id("copilot", "x-request-id", scenario, &obs.take(), false);
}
