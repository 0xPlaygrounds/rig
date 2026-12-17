//! Cassette-backed Venice streaming coverage.

use super::super::{DEFAULT_MODEL, support::with_venice_cassette};
use crate::smoke_suites::run_streaming_smoke;

#[tokio::test]
async fn streaming_smoke() {
    with_venice_cassette("streaming/streaming_smoke", |client| async move {
        run_streaming_smoke(client.completion(DEFAULT_MODEL)).await;
    })
    .await;
}
