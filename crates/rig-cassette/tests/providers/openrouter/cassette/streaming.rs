//! Cassette-backed OpenRouter streaming coverage.

use super::super::{DEFAULT_MODEL, support::with_openrouter_cassette};
use crate::smoke_suites::run_example_streaming_prompt;

#[tokio::test]
async fn example_streaming_prompt() {
    with_openrouter_cassette("streaming/example_streaming_prompt", |client| async move {
        run_example_streaming_prompt(client.completion(DEFAULT_MODEL)).await;
    })
    .await;
}
