//! Mistral permission-control regression coverage.

use anyhow::Result;
use rig::providers::openai::wire::MISTRAL;
use rig_test_support::cassette_models::OpenAiModels;

use super::TOOL_MODEL;
use crate::permission_control::{DEFAULT_PREAMBLE, run_prompt_example, run_streaming_example};

#[tokio::test]
#[ignore = "requires MISTRAL_API_KEY"]
async fn permission_control_prompt_example() -> Result<()> {
    let mistral = OpenAiModels::from_env_for(&MISTRAL).expect("MISTRAL_API_KEY should be set");
    run_prompt_example(
        rig::AgentBuilder::new(mistral.completion(TOOL_MODEL)),
        DEFAULT_PREAMBLE,
        false,
        2,
        Some(2),
        false,
    )
    .await
}

#[tokio::test]
#[ignore = "requires MISTRAL_API_KEY"]
async fn permission_control_streaming_example() -> Result<()> {
    let mistral = OpenAiModels::from_env_for(&MISTRAL).expect("MISTRAL_API_KEY should be set");
    run_streaming_example(
        rig::AgentBuilder::new(mistral.completion(TOOL_MODEL)),
        false,
        Some(2),
    )
    .await
}
