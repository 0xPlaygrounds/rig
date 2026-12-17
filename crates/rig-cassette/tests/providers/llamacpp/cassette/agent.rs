//! llama.cpp agent completion smoke test.

use super::super::cassette_support::*;
use crate::smoke_suites::run_agent_smoke;

#[tokio::test]
async fn completion_smoke() {
    with_llamacpp_cassette("agent/completion_smoke", |client| async move {
        run_agent_smoke(client.completion(CASSETTE_MODEL)).await;
    })
    .await;
}
