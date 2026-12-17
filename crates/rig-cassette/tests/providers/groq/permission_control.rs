//! Groq permission-control regression coverage.

use anyhow::Result;
use rig::providers::openai::wire::GROQ;
use rig_test_support::cassette_models::OpenAiModels;

use super::{PERMISSION_CONTROL_PROMPT_MODEL, PERMISSION_CONTROL_STREAMING_MODEL};
use crate::permission_control::{DEFAULT_PREAMBLE, run_prompt_example, run_streaming_example};

#[tokio::test]
#[ignore = "requires GROQ_API_KEY"]
async fn permission_control_prompt_example() -> Result<()> {
    let groq = OpenAiModels::from_env_for(&GROQ).expect("GROQ_API_KEY should be set");
    run_prompt_example(
        rig::AgentBuilder::new(groq.completion(PERMISSION_CONTROL_PROMPT_MODEL)),
        DEFAULT_PREAMBLE,
        true,
        2,
        None,
        false,
    )
    .await
}

#[tokio::test]
#[ignore = "requires GROQ_API_KEY"]
async fn permission_control_streaming_example() -> Result<()> {
    let groq = OpenAiModels::from_env_for(&GROQ).expect("GROQ_API_KEY should be set");
    run_streaming_example(
        rig::AgentBuilder::new(groq.completion(PERMISSION_CONTROL_STREAMING_MODEL)),
        true,
        None,
    )
    .await
}
