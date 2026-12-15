//! Cassette-backed Doubleword structured output coverage.

use super::super::{DEFAULT_MODEL, support::with_doubleword_cassette};
use crate::support::{
    STRUCTURED_OUTPUT_PROMPT, SmokeStructuredOutput, assert_smoke_structured_output,
};

#[tokio::test]
async fn structured_output_smoke() {
    with_doubleword_cassette(
        "structured_output/structured_output_smoke",
        |client| async move {
            let response: SmokeStructuredOutput =
                rig::AgentBuilder::new(client.completion(DEFAULT_MODEL))
                    .build()
                    .prompt(STRUCTURED_OUTPUT_PROMPT)
                    .typed()
                    .await
                    .expect("structured output prompt should succeed")
                    .output;
            assert_smoke_structured_output(&response);
        },
    )
    .await;
}
