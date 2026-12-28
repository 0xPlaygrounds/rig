//! Cassette-backed Doubleword streaming coverage.

use super::super::{DEFAULT_MODEL, support::with_doubleword_cassette};
use crate::smoke_suites::run_streaming_smoke;

#[tokio::test]
async fn streaming_smoke() {
    with_doubleword_cassette("streaming/streaming_smoke", |client| async move {
        run_streaming_smoke(client.completion(DEFAULT_MODEL)).await;
    })
    .await;
}
