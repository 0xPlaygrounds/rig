//! Raw provider response capture on Perplexity's streaming chat-completions path.

use rig::providers::perplexity;
use serde_json::json;

use super::super::support::with_perplexity_cassette;
use crate::raw_capture::{assert_normalized_lacks, capture_terminal};
use crate::raw_capture_suites::single_word_pong_request;
use crate::support::{Observed, normalized_without_raw};

#[tokio::test]
async fn stream_raw_exposes_terminal_usage_and_object() {
    const SCENARIO: &str = "raw_stream_capture_matrix/stream_raw_exposes_terminal_usage_and_object";
    let observed = Observed::default();
    let sink = observed.clone();
    with_perplexity_cassette(
        "raw_stream_capture_matrix/stream_raw_exposes_terminal_usage_and_object",
        |client| async move {
            capture_terminal(
                client.completion(perplexity::SONAR),
                single_word_pong_request(16),
                sink,
            )
            .await
            .expect("the stream should open");
        },
    )
    .await;
    let terminal = observed.take();
    let frames = crate::cassettes::recorded_sse_json_frames("perplexity", SCENARIO);
    let frame = frames.last().expect("recorded stream must carry frames");
    assert!(frame["usage"].is_object());
    assert!(frame["choices"][0]["finish_reason"].is_string());
    let recorded_object = frame["object"].as_str().expect("object tag");
    let recorded_usage = &frame["usage"];
    let raw = &terminal.raw;
    for key in ["prompt_tokens", "completion_tokens", "total_tokens"] {
        assert_eq!(raw["usage"][key], recorded_usage[key]);
    }
    assert!(
        recorded_object.starts_with("chat.completion."),
        "{recorded_object}"
    );
    assert_eq!(raw["object"], json!("chat.completion"));
    assert_normalized_lacks(&normalized_without_raw(terminal.clone()), &["object"]);
    assert!(recorded_usage.get("cost").is_some());
    assert_eq!(raw["usage"].get("cost"), recorded_usage.get("cost"));
    assert_eq!(
        terminal.usage.cost.map(|c| c.total),
        recorded_usage["cost"]["total_cost"].as_f64()
    );
}
