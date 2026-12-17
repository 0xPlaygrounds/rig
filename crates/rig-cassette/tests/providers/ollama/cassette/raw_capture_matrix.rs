//! Raw response capture on Ollama's Chat Completions route.

use super::super::{CASSETTE_MODEL, support::with_ollama_cassette};
use crate::raw_capture::capture_completion;
use crate::raw_capture_suites::{assert_chat_raw_exposes_envelope, captured_word_request};
use crate::support::Observed;

#[tokio::test]
async fn raw_exposes_envelope_fields() {
    let scenario = "raw_capture_matrix/raw_exposes_envelope_fields";
    let sink = Observed::default();
    let parked = sink.clone();
    with_ollama_cassette(
        "raw_capture_matrix/raw_exposes_envelope_fields",
        |client| async move {
            capture_completion(
                client.completion(CASSETTE_MODEL),
                captured_word_request(1024),
                parked,
            )
            .await
            .expect("the recorded turn replays");
        },
    )
    .await;
    assert_chat_raw_exposes_envelope("ollama", scenario, sink.take());
}
