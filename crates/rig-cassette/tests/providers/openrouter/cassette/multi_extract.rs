//! OpenRouter multi-extract regression coverage.

use anyhow::Result;

use super::super::{DEFAULT_MODEL, support::with_openrouter_cassette_result};
use crate::cassettes::CassetteSpec;
use crate::smoke_suites::{MULTI_EXTRACT_MODERN_INPUTS, run_multi_extract_basic};

#[tokio::test]
async fn batch_multi_extract_chain() -> Result<()> {
    with_openrouter_cassette_result(
        CassetteSpec::new("multi_extract/batch_multi_extract_chain").unordered(),
        |c| async move {
            run_multi_extract_basic(
                std::array::from_fn(|_| rig::AgentBuilder::new(c.completion(DEFAULT_MODEL))),
                MULTI_EXTRACT_MODERN_INPUTS,
            )
            .await
        },
    )
    .await
}
