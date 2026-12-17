//! ChatGPT agent completion smoke test.

use crate::chatgpt::{LIVE_MODEL, live_client};
use crate::smoke_suites::run_agent_smoke;

#[tokio::test]
#[ignore = "requires ChatGPT credentials or existing OAuth cache"]
async fn completion_smoke() {
    run_agent_smoke(live_client().await.completion(LIVE_MODEL)).await;
}
