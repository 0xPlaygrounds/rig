//! OpenAI reasoning-enabled tool roundtrip tests.

use super::super::support::{stateless, with_openai_cassette};
use crate::smoke_suites::run_reasoning_tool_nonstreaming;

#[tokio::test]
async fn nonstreaming() {
    with_openai_cassette("reasoning_tool_roundtrip/nonstreaming", |c| async move {
        run_reasoning_tool_nonstreaming(
            rig::AgentBuilder::new(c.openai.completion("gpt-5.2"))
                .max_tokens(4096)
                .reasoning(rig::completion::Effort::High)
                .provider_options(stateless())
                .max_turns(2),
            "openai",
        )
        .await;
    })
    .await;
}
