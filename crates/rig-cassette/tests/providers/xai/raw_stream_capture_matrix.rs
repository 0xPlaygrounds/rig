//! Raw provider response capture on xAI's streaming Responses path.

use rig::completion::{CompletionRequest, FinishReason};
use rig::providers::xai;
use serde_json::json;

use super::support::with_xai_cassette_result;
use crate::raw_capture::{assert_normalized_lacks, capture_terminal};
use crate::support::{Observed, normalized_without_raw};

#[tokio::test]
async fn stream_raw_exposes_terminal_status() {
    const SCENARIO: &str = "raw_stream_capture_matrix/stream_raw_exposes_terminal_status";
    let sink = Observed::default();
    with_xai_cassette_result(
        "raw_stream_capture_matrix/stream_raw_exposes_terminal_status",
        |client| {
            let req = CompletionRequest::new("Reply with the single word: pong")
                .additional_params(json!({ "store": false }));
            capture_terminal(client.completion(xai::GROK_3_MINI), req, sink.clone())
        },
    )
    .await
    .expect("stream_raw_exposes_terminal_status should replay from its cassette");

    let terminal = sink.take();
    let frames = crate::cassettes::recorded_sse_json_frames("xai", SCENARIO);
    let mut completed = frames.iter().filter(|f| f["type"] == "response.completed");
    let response = &completed.next().expect("response.completed")["response"];
    assert!(
        completed.next().is_none(),
        "exactly one response.completed event"
    );
    assert!(response["usage"].is_object());
    assert_eq!(
        terminal.raw["status"],
        json!(response["status"].as_str().expect("status"))
    );
    assert_eq!(
        terminal.raw["usage"]["output_tokens"],
        json!(
            response["usage"]["output_tokens"]
                .as_u64()
                .expect("output_tokens")
        )
    );
    assert_eq!(terminal.finish_reason(), Some(FinishReason::Stop));
    assert_normalized_lacks(&normalized_without_raw(terminal), &["status"]);
}
