//! Raw response capture on Ollama's streamed Chat Completions route.

use super::super::{CASSETTE_MODEL, support::with_ollama_cassette};
use crate::raw_capture::capture_text_and_terminal;
use crate::raw_capture_suites::{
    assert_chat_stream_terminal_reproduces_usage, streamed_word_request,
};
use crate::support::Observed;

#[tokio::test]
async fn stream_terminal_reproduces_the_usage_chunk() {
    let scenario = "raw_stream_capture_matrix/stream_terminal_reproduces_the_usage_chunk";
    let sink = Observed::default();
    let parked = sink.clone();
    with_ollama_cassette(
        "raw_stream_capture_matrix/stream_terminal_reproduces_the_usage_chunk",
        |client| async move {
            capture_text_and_terminal(
                client.completion(CASSETTE_MODEL),
                streamed_word_request(1024),
                parked,
            )
            .await
            .expect("the recorded stream replays");
        },
    )
    .await;
    let (text, terminal) = sink.take();
    assert_chat_stream_terminal_reproduces_usage("ollama", scenario, &text, &terminal);
}
