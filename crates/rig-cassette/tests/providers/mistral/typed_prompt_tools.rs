//! Mistral typed-output plus tool-call coverage.

use anyhow::Result;
use rig::providers::openai::wire::MISTRAL;
use rig_test_support::cassette_models::OpenAiModels;

use super::TOOL_MODEL;
use crate::smoke_suites::{WEATHER_MINIFIED_PREAMBLE, run_typed_prompt_weather};

#[tokio::test]
#[ignore = "requires MISTRAL_API_KEY"]
async fn prompt_typed_with_tool_call_roundtrip() -> Result<()> {
    let client = OpenAiModels::from_env_for(&MISTRAL).expect("MISTRAL_API_KEY should be set");
    run_typed_prompt_weather(
        rig::AgentBuilder::new(client.completion(TOOL_MODEL)).max_tokens(256),
        WEATHER_MINIFIED_PREAMBLE,
        "Hello, whats the weather in London?",
        None,
        None,
    )
    .await
}
