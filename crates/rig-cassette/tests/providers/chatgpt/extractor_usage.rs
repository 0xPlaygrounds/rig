//! Integration tests for ChatGPT extractor usage tracking.

use anyhow::Result;

use crate::chatgpt::{LIVE_MODEL, live_client};
use crate::smoke_suites::{
    run_extract_and_with_usage_same, run_extract_backward_compat, run_extract_with_chat_history,
    run_extract_with_usage, run_usage_tracking_different_schemas,
};

#[tokio::test]
#[ignore = "requires ChatGPT credentials or existing OAuth cache"]
async fn extract_backward_compatibility() -> Result<()> {
    run_extract_backward_compat(live_client().await.completion(LIVE_MODEL)).await
}

#[tokio::test]
#[ignore = "requires ChatGPT credentials or existing OAuth cache"]
async fn extract_with_usage_returns_data_and_usage() -> Result<()> {
    run_extract_with_usage(live_client().await.completion(LIVE_MODEL)).await
}

#[tokio::test]
#[ignore = "requires ChatGPT credentials or existing OAuth cache"]
async fn extract_with_chat_history_with_usage_works() -> Result<()> {
    run_extract_with_chat_history(live_client().await.completion(LIVE_MODEL)).await
}

#[tokio::test]
#[ignore = "requires ChatGPT credentials or existing OAuth cache"]
async fn extract_and_extract_with_usage_return_same_data() -> Result<()> {
    run_extract_and_with_usage_same(live_client().await.completion(LIVE_MODEL)).await
}

#[tokio::test]
#[ignore = "requires ChatGPT credentials or existing OAuth cache"]
async fn usage_tracking_works_for_different_schemas() -> Result<()> {
    let client = live_client().await;
    run_usage_tracking_different_schemas(
        client.completion(LIVE_MODEL),
        client.completion(LIVE_MODEL),
    )
    .await
}
