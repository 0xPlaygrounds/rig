//! Anthropic reasoning-enabled tool roundtrip tests.

use rig::providers::anthropic::completion::CLAUDE_SONNET_4_6;

use super::super::support::with_anthropic_cassette;
use crate::smoke_suites::run_reasoning_tool_nonstreaming;

#[tokio::test]
async fn nonstreaming() {
    with_anthropic_cassette("reasoning_tool_roundtrip/nonstreaming", |c| async move {
        run_reasoning_tool_nonstreaming(
            rig::AgentBuilder::new(c.completion(CLAUDE_SONNET_4_6))
                .max_tokens(16384)
                .additional_params(serde_json::json!({ "thinking": { "type": "adaptive" } }))
                .max_turns(2),
            "anthropic",
        )
        .await;
    })
    .await;
}
