//! DeepSeek agent completion smoke test.

use rig::providers::deepseek;

use super::support::with_deepseek_cassette;
use crate::smoke_suites::run_agent_smoke;

#[tokio::test]
async fn completion_smoke() {
    with_deepseek_cassette("agent/completion_smoke", |client| async move {
        run_agent_smoke(client.completion(deepseek::DEEPSEEK_V4_FLASH)).await;
    })
    .await;
}
