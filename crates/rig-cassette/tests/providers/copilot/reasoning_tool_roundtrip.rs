//! Copilot reasoning-enabled tool roundtrip tests.

use crate::copilot::{live_client, live_responses_model, with_copilot_cassette};
use crate::smoke_suites::{run_reasoning_tool_nonstreaming, run_reasoning_tool_streaming};

#[tokio::test]
#[ignore = "requires Copilot credentials or existing OAuth cache"]
async fn streaming() {
    let stats = run_reasoning_tool_streaming(
        rig::AgentBuilder::new(live_client().await.completion(live_responses_model()))
            .max_tokens(4096)
            .reasoning(rig::completion::Effort::High),
        "copilot",
        3,
    )
    .await;
    if stats.reasoning_block_count > 0 {
        assert!(
            stats.reasoning_has_encrypted || stats.reasoning_content_types.contains(&"Summary"),
            "[copilot] Expected encrypted or summary reasoning content. Got: {:?}",
            stats.reasoning_content_types
        );
    }
}

#[tokio::test]
async fn nonstreaming() {
    with_copilot_cassette("reasoning_tool_roundtrip/nonstreaming", |c| async move {
        run_reasoning_tool_nonstreaming(
            rig::AgentBuilder::new(c.completion(live_responses_model()))
                .max_tokens(4096)
                .reasoning(rig::completion::Effort::High)
                .max_turns(2),
            "copilot",
        )
        .await;
    })
    .await;
}
