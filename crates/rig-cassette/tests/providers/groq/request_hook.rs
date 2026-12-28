//! Groq request-hook regression coverage.

use anyhow::Result;
use rig::providers::openai::wire::GROQ;
use rig_test_support::cassette_models::OpenAiModels;

use super::REQUEST_HOOK_MODEL;
use crate::smoke_suites::run_request_hook_records_prompt_and_response;

#[tokio::test]
#[ignore = "requires GROQ_API_KEY"]
async fn request_hook_records_prompt_and_response() -> Result<()> {
    let groq = OpenAiModels::from_env_for(&GROQ).expect("GROQ_API_KEY should be set");
    run_request_hook_records_prompt_and_response(groq.completion(REQUEST_HOOK_MODEL)).await
}
