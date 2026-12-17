//! Raw provider response capture on OpenRouter's streaming chat-completions path.

use serde_json::json;

use super::super::DEFAULT_MODEL;
use super::super::support::with_openrouter_cassette_result;
use crate::raw_capture::{capture_text_and_terminal, chat};
use crate::raw_capture_suites::single_word_pong_request;
use crate::support::Observed;

#[tokio::test]
async fn stream_raw_exposes_terminal_cost_and_provider() {
    const SCENARIO: &str =
        "raw_stream_capture_matrix/stream_raw_exposes_terminal_cost_and_provider";
    let sink = Observed::default();
    with_openrouter_cassette_result(
        "raw_stream_capture_matrix/stream_raw_exposes_terminal_cost_and_provider",
        |client| {
            capture_text_and_terminal(
                client.completion(DEFAULT_MODEL),
                single_word_pong_request(16),
                sink.clone(),
            )
        },
    )
    .await
    .expect("stream_raw_exposes_terminal_cost_and_provider should replay from its cassette");
    let (text, terminal) = sink.take();
    assert!(!text.is_empty());

    let frame = chat::recorded_sole_usage_frame("openrouter", SCENARIO);
    let recorded_cost = frame["usage"]["cost"]
        .as_f64()
        .expect("OpenRouter terminal usage reports cost");
    let recorded_provider = frame["provider"]
        .as_str()
        .expect("OpenRouter frames name routed provider");
    assert_eq!(terminal.raw["usage"]["cost"], json!(recorded_cost));
    assert_eq!(terminal.raw["provider"], json!(recorded_provider));
    assert_eq!(terminal.provider(), "openrouter");
    assert_eq!(terminal.usage.cost.map(|c| c.total), Some(recorded_cost));
}
