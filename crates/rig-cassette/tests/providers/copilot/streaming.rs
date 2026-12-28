//! Copilot streaming coverage, including the migrated example path.

use crate::copilot::{LIVE_MODEL, with_copilot_cassette};
use crate::smoke_suites::run_example_streaming_prompt;

#[tokio::test]
async fn example_streaming_prompt() {
    with_copilot_cassette("streaming/example_streaming_prompt", |client| async move {
        run_example_streaming_prompt(client.completion(LIVE_MODEL)).await;
    })
    .await;
}
