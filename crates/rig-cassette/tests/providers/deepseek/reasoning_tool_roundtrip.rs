//! DeepSeek reasoning-enabled tool roundtrip tests.

use rig::providers::deepseek;

use super::support::with_deepseek_cassette;
use crate::smoke_suites::run_reasoning_tool_nonstreaming;

#[tokio::test]
async fn nonstreaming() {
    with_deepseek_cassette("reasoning_tool_roundtrip/nonstreaming", |c| async move {
        run_reasoning_tool_nonstreaming(
            rig::AgentBuilder::new(c.completion(deepseek::DEEPSEEK_V4_FLASH))
                .max_tokens(4096)
                .additional_params(serde_json::json!({ "thinking": { "type": "enabled" } }))
                .max_turns(2),
            "deepseek",
        )
        .await;
    })
    .await;
}
