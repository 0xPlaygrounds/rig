//! xAI typed-output plus tool-call coverage.

use anyhow::Result;
use rig::providers::xai;

use super::support::with_xai_cassette_result;
use crate::smoke_suites::{WEATHER_MINIFIED_PREAMBLE, run_typed_prompt_weather, store_false};

#[tokio::test]
async fn prompt_typed_with_tool_call_roundtrip() -> Result<()> {
    with_xai_cassette_result(
        "typed_prompt_tools/prompt_typed_with_tool_call_roundtrip",
        |c| async move {
            run_typed_prompt_weather(
                rig::AgentBuilder::new(c.completion(xai::GROK_4)).additional_params(store_false()),
                WEATHER_MINIFIED_PREAMBLE,
                "Hello, whats the weather in London?",
                Some(2),
                None,
            )
            .await
        },
    )
    .await
}
