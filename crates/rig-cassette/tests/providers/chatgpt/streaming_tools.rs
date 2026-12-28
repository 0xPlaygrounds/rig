//! ChatGPT streaming tools coverage.

use crate::chatgpt::{LIVE_MODEL, live_client};
use crate::smoke_suites::{run_example_streaming_with_tools, run_streaming_tools_smoke};

#[tokio::test]
#[ignore = "requires ChatGPT credentials or existing OAuth cache"]
async fn streaming_tools_smoke() {
    run_streaming_tools_smoke(live_client().await.completion(LIVE_MODEL), None).await;
}

#[tokio::test]
#[ignore = "requires ChatGPT credentials or existing OAuth cache"]
async fn example_streaming_with_tools() {
    run_example_streaming_with_tools(live_client().await.completion(LIVE_MODEL), None, None).await;
}
