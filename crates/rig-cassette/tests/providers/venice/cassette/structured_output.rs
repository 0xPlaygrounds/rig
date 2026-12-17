//! Cassette-backed Venice structured output coverage.

use super::super::{TOOL_MODEL, support::with_venice_cassette};
use crate::smoke_suites::run_structured_output_smoke;

#[tokio::test]
async fn structured_output_smoke() {
    with_venice_cassette(
        "structured_output/structured_output_smoke",
        |client| async move {
            run_structured_output_smoke(client.completion(TOOL_MODEL)).await;
        },
    )
    .await;
}
