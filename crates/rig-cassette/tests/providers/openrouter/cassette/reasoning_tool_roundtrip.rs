//! OpenRouter reasoning tool roundtrip tests.

use super::super::support::with_openrouter_cassette;
use crate::smoke_suites::run_reasoning_tool_nonstreaming;

#[tokio::test]
async fn nonstreaming() {
    with_openrouter_cassette("reasoning_tool_roundtrip/nonstreaming", |c| async move {
        run_reasoning_tool_nonstreaming(
            rig::AgentBuilder::new(c.completion("openai/gpt-5.2"))
                .max_tokens(4096)
                .reasoning(rig::completion::Effort::High)
                .additional_params(serde_json::json!({ "include_reasoning": true }))
                .max_turns(2),
            "openrouter",
        )
        .await;
    })
    .await;
}
