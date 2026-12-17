//! Mistral request-hook regression coverage.

use anyhow::Result;
use rig::providers::openai::wire::MISTRAL;
use rig_test_support::cassette_models::OpenAiModels;

use super::DEFAULT_MODEL;
use crate::smoke_suites::run_request_hook_records_prompt_and_response;

#[tokio::test]
#[ignore = "requires MISTRAL_API_KEY"]
async fn request_hook_records_prompt_and_response() -> Result<()> {
    let mistral = OpenAiModels::from_env_for(&MISTRAL).expect("MISTRAL_API_KEY should be set");
    run_request_hook_records_prompt_and_response(mistral.completion(DEFAULT_MODEL)).await
}
