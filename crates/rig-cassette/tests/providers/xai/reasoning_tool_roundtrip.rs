//! xAI reasoning tool roundtrip tests.

use rig::providers::xai;

use super::support::with_xai_cassette;
use crate::smoke_suites::{run_reasoning_tool_nonstreaming, store_false};

#[tokio::test]
async fn nonstreaming() {
    with_xai_cassette("reasoning_tool_roundtrip/nonstreaming", |c| async move {
        run_reasoning_tool_nonstreaming(
            rig::AgentBuilder::new(c.completion(xai::GROK_3_MINI))
                .max_tokens(4096)
                .additional_params(store_false())
                .max_turns(2),
            "xai",
        )
        .await;
    })
    .await;
}
