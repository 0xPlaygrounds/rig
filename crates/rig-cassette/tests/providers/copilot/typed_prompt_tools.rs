//! Copilot typed-output plus tool-call coverage.

use anyhow::Result;

use crate::copilot::{live_responses_model, with_copilot_cassette_result};
use crate::smoke_suites::{WEATHER_JSON_PREAMBLE, run_typed_prompt_weather};

#[tokio::test]
async fn prompt_typed_with_tool_call_roundtrip() -> Result<()> {
    with_copilot_cassette_result(
        "typed_prompt_tools/prompt_typed_with_tool_call_roundtrip",
        |c| async move {
            run_typed_prompt_weather(
                rig::AgentBuilder::new(c.completion(live_responses_model())),
                WEATHER_JSON_PREAMBLE,
                "Hello, what's the weather in London?",
                Some(2),
                None,
            )
            .await
        },
    )
    .await
}
