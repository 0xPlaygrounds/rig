//! Integration tests for Mistral extractor usage tracking.

use anyhow::Result;
use rig::providers::openai::wire::MISTRAL;
use rig_test_support::cassette_models::OpenAiModels;

use super::DEFAULT_MODEL;
use crate::smoke_suites::{
    run_extract_and_with_usage_same, run_extract_backward_compat, run_extract_with_chat_history,
    run_extract_with_usage, run_usage_tracking_different_schemas,
};

fn mistral() -> OpenAiModels {
    OpenAiModels::from_env_for(&MISTRAL).expect("MISTRAL_API_KEY should be set")
}

#[tokio::test]
#[ignore = "requires MISTRAL_API_KEY"]
async fn extract_backward_compatibility() -> Result<()> {
    run_extract_backward_compat(mistral().completion(DEFAULT_MODEL)).await
}

#[tokio::test]
#[ignore = "requires MISTRAL_API_KEY"]
async fn extract_with_usage_returns_data_and_usage() -> Result<()> {
    run_extract_with_usage(mistral().completion(DEFAULT_MODEL)).await
}

#[tokio::test]
#[ignore = "requires MISTRAL_API_KEY"]
async fn extract_with_chat_history_with_usage_works() -> Result<()> {
    run_extract_with_chat_history(mistral().completion(DEFAULT_MODEL)).await
}

#[tokio::test]
#[ignore = "requires MISTRAL_API_KEY"]
async fn extract_and_extract_with_usage_return_same_data() -> Result<()> {
    run_extract_and_with_usage_same(mistral().completion(DEFAULT_MODEL)).await
}

#[tokio::test]
#[ignore = "requires MISTRAL_API_KEY"]
async fn usage_tracking_works_for_different_schemas() -> Result<()> {
    let client = mistral();
    run_usage_tracking_different_schemas(
        client.completion(DEFAULT_MODEL),
        client.completion(DEFAULT_MODEL),
    )
    .await
}
