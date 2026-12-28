//! Raw provider response capture on Venice's streaming chat-completions path.

use serde_json::json;

use super::super::DEFAULT_MODEL;
use super::super::support::with_venice_cassette_result;
use crate::raw_capture::{capture_text_and_terminal, chat};
use crate::raw_capture_suites::single_word_pong_request;
use crate::support::Observed;

#[tokio::test]
async fn stream_raw_exposes_terminal_cost() {
    const SCENARIO: &str = "raw_stream_capture_matrix/stream_raw_exposes_terminal_cost";
    let sink = Observed::default();
    with_venice_cassette_result(
        "raw_stream_capture_matrix/stream_raw_exposes_terminal_cost",
        |client| {
            let request = single_word_pong_request(16)
                .additional_params(json!({"venice_parameters": {"disable_thinking": true}}));
            capture_text_and_terminal(client.completion(DEFAULT_MODEL), request, sink.clone())
        },
    )
    .await
    .expect("stream_raw_exposes_terminal_cost should replay from its cassette");

    let (_, terminal) = sink.take();
    let frame = chat::recorded_sole_usage_frame("venice", SCENARIO);
    let recorded_cost = frame["cost"]["usd"]
        .as_f64()
        .expect("Venice stamps cost on terminal frame");
    let frames = crate::cassettes::recorded_sse_json_frames("venice", SCENARIO);
    assert_eq!(frames.iter().filter(|f| f.get("cost").is_some()).count(), 1);
    assert_eq!(terminal.raw["cost"]["usd"], json!(recorded_cost));
    assert_eq!(terminal.raw["object"], json!("chat.completion"));
    assert_eq!(terminal.usage.cost.map(|c| c.total), Some(recorded_cost));
}
