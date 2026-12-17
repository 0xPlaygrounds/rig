//! Anthropic Messages API tool-argument shape regression tests.

use rig::providers::anthropic;

use super::super::support::with_anthropic_cassette;
use crate::smoke_suites::run_nested_tool_args_nonstreaming;

#[tokio::test]
async fn nested_arguments_roundtrip_nonstreaming() {
    with_anthropic_cassette(
        "messages_tool_args/nested_arguments_roundtrip_nonstreaming",
        |c| async move {
            run_nested_tool_args_nonstreaming(
                rig::AgentBuilder::new(c.completion(anthropic::completion::CLAUDE_SONNET_4_6))
                    .max_tokens(2048),
            )
            .await;
        },
    )
    .await;
}
