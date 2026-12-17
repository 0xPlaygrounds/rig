//! ChatGPT reasoning-enabled tool roundtrip tests.

use crate::chatgpt::{LIVE_MODEL, live_client};
use crate::smoke_suites::run_reasoning_tool_streaming;

#[tokio::test]
#[ignore = "requires ChatGPT credentials or existing OAuth cache"]
async fn streaming() {
    let stats = run_reasoning_tool_streaming(
        rig::AgentBuilder::new(live_client().await.completion(LIVE_MODEL))
            .max_tokens(4096)
            .reasoning(rig::completion::Effort::High),
        "chatgpt",
        3,
    )
    .await;
    if stats.reasoning_block_count > 0 {
        assert!(
            stats.reasoning_has_encrypted || stats.reasoning_content_types.contains(&"Summary"),
            "[chatgpt] Expected encrypted or summary reasoning content. Got: {:?}",
            stats.reasoning_content_types
        );
    }
}
