//! Gemini reasoning tool roundtrip tests.

use rig::completion::Reasoning;
use rig::providers::gemini::extension as gemini;

use super::super::support::with_gemini_cassette;
use crate::smoke_suites::run_reasoning_tool_nonstreaming;

#[tokio::test]
async fn nonstreaming() {
    with_gemini_cassette("reasoning_tool_roundtrip/nonstreaming", |c| async move {
        run_reasoning_tool_nonstreaming(
            rig::AgentBuilder::new(c.completion("gemini-2.5-flash"))
                .max_tokens(4096)
                .reasoning(Reasoning::Budget { tokens: 4096 })
                .opt(gemini::INCLUDE_THOUGHTS, true)
                .max_turns(2),
            "gemini",
        )
        .await;
    })
    .await;
}
