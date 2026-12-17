//! ChatGPT streaming smoke tests.

use crate::chatgpt::{LIVE_MODEL, live_client};
use crate::smoke_suites::{run_example_streaming_prompt, run_streaming_smoke};

#[tokio::test]
#[ignore = "requires ChatGPT credentials or existing OAuth cache"]
async fn streaming_smoke() {
    run_streaming_smoke(live_client().await.completion(LIVE_MODEL)).await;
}

#[tokio::test]
#[ignore = "requires ChatGPT credentials or existing OAuth cache"]
async fn example_streaming_prompt() {
    run_example_streaming_prompt(live_client().await.completion(LIVE_MODEL)).await;
}
