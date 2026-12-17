//! Gemini agent completion smoke test.

use rig::providers::gemini;

use super::super::support::with_gemini_cassette;
use crate::smoke_suites::run_agent_smoke;

#[tokio::test]
async fn completion_smoke() {
    with_gemini_cassette("agent/completion_smoke", |client| async move {
        run_agent_smoke(client.completion(gemini::completion::GEMINI_2_5_FLASH)).await;
    })
    .await;
}
