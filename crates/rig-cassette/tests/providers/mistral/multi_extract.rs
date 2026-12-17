//! Mistral multi-extract regression coverage.

use anyhow::Result;
use rig::providers::openai::wire::MISTRAL;
use rig_test_support::cassette_models::OpenAiModels;

use super::DEFAULT_MODEL;
use crate::smoke_suites::run_multi_extract_validated;

#[tokio::test]
#[ignore = "requires MISTRAL_API_KEY"]
async fn batch_multi_extract_chain() -> Result<()> {
    let mistral = OpenAiModels::from_env_for(&MISTRAL).expect("MISTRAL_API_KEY should be set");
    run_multi_extract_validated(|| rig::AgentBuilder::new(mistral.completion(DEFAULT_MODEL))).await
}
