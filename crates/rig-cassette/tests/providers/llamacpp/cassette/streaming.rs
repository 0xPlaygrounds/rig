//! llama.cpp streaming coverage, including the migrated example path.

use super::super::cassette_support::*;
use crate::smoke_suites::run_example_streaming_prompt;

#[tokio::test]
async fn example_streaming_prompt() {
    with_llamacpp_cassette("streaming/example_streaming_prompt", |client| async move {
        run_example_streaming_prompt(client.completion(CASSETTE_MODEL)).await;
    })
    .await;
}
