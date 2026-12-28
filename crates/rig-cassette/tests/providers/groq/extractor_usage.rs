//! Integration tests for Groq extractor usage tracking.

use anyhow::Result;
use rig::providers::openai::wire::GROQ;
use rig_test_support::cassette_models::OpenAiModels;

use super::{
    EXTRACTOR_USAGE_BACKWARD_MODEL, EXTRACTOR_USAGE_CHAT_HISTORY_MODEL,
    EXTRACTOR_USAGE_SAME_DATA_MODEL, EXTRACTOR_USAGE_TRACKING_MODEL,
    EXTRACTOR_USAGE_WITH_USAGE_MODEL,
};
use crate::smoke_suites::{
    run_extract_and_with_usage_same, run_extract_backward_compat, run_extract_with_chat_history,
    run_extract_with_usage, run_usage_tracking_different_schemas,
};

fn groq() -> OpenAiModels {
    OpenAiModels::from_env_for(&GROQ).expect("GROQ_API_KEY should be set")
}

#[tokio::test]
#[ignore = "requires GROQ_API_KEY"]
async fn extract_backward_compatibility() -> Result<()> {
    run_extract_backward_compat(groq().completion(EXTRACTOR_USAGE_BACKWARD_MODEL)).await
}

#[tokio::test]
#[ignore = "requires GROQ_API_KEY"]
async fn extract_with_usage_returns_data_and_usage() -> Result<()> {
    run_extract_with_usage(groq().completion(EXTRACTOR_USAGE_WITH_USAGE_MODEL)).await
}

#[tokio::test]
#[ignore = "requires GROQ_API_KEY"]
async fn extract_with_chat_history_with_usage_works() -> Result<()> {
    run_extract_with_chat_history(groq().completion(EXTRACTOR_USAGE_CHAT_HISTORY_MODEL)).await
}

#[tokio::test]
#[ignore = "requires GROQ_API_KEY"]
async fn extract_and_extract_with_usage_return_same_data() -> Result<()> {
    run_extract_and_with_usage_same(groq().completion(EXTRACTOR_USAGE_SAME_DATA_MODEL)).await
}

#[tokio::test]
#[ignore = "requires GROQ_API_KEY"]
async fn usage_tracking_works_for_different_schemas() -> Result<()> {
    let client = groq();
    run_usage_tracking_different_schemas(
        client.completion(EXTRACTOR_USAGE_TRACKING_MODEL),
        client.completion(EXTRACTOR_USAGE_TRACKING_MODEL),
    )
    .await
}
