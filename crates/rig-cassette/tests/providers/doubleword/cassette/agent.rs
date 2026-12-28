//! Cassette-backed Doubleword completion coverage.

use super::super::{DEFAULT_MODEL, support::with_doubleword_cassette};
use crate::smoke_suites::run_agent_smoke;

#[tokio::test]
async fn completion_smoke() {
    with_doubleword_cassette("agent/completion_smoke", |client| async move {
        run_agent_smoke(client.completion(DEFAULT_MODEL)).await;
    })
    .await;
}
