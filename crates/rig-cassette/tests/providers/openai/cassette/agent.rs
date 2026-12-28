//! OpenAI agent completion smoke test.

use rig::providers::openai;

use super::super::support::with_openai_cassette;
use crate::smoke_suites::run_agent_smoke;

#[tokio::test]
async fn completion_smoke() {
    with_openai_cassette("agent/completion_smoke", |client| async move {
        run_agent_smoke(client.openai.completion(openai::GPT_4O)).await;
    })
    .await;
}
