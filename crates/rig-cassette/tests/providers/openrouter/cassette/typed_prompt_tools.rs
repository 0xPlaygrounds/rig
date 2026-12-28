//! OpenRouter typed-output plus tool-call coverage.

use anyhow::Result;

use super::super::{TOOL_MODEL, support::with_openrouter_cassette_result};
use crate::smoke_suites::{WEATHER_MINIFIED_PREAMBLE, run_typed_prompt_weather};

#[tokio::test]
async fn prompt_typed_with_tool_call_roundtrip() -> Result<()> {
    with_openrouter_cassette_result(
        "typed_prompt_tools/prompt_typed_with_tool_call_roundtrip",
        |c| async move {
            run_typed_prompt_weather(
                rig::AgentBuilder::new(c.completion(TOOL_MODEL)),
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
