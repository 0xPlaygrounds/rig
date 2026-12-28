//! Cassette-backed Doubleword structured output coverage.

use super::super::{DEFAULT_MODEL, support::with_doubleword_cassette};
use crate::smoke_suites::run_structured_output_smoke;

#[tokio::test]
async fn structured_output_smoke() {
    with_doubleword_cassette(
        "structured_output/structured_output_smoke",
        |client| async move {
            run_structured_output_smoke(client.completion(DEFAULT_MODEL)).await;
        },
    )
    .await;
}
