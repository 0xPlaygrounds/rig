//! xAI multi-extract regression coverage.

use anyhow::Result;
use rig::providers::xai;

use super::support::with_xai_cassette_result;
use crate::cassettes::CassetteSpec;
use crate::smoke_suites::{run_multi_extract_validated, store_false};

#[tokio::test]
async fn batch_multi_extract_chain() -> Result<()> {
    with_xai_cassette_result(
        CassetteSpec::new("multi_extract/batch_multi_extract_chain").unordered(),
        |c| async move {
            run_multi_extract_validated(|| {
                rig::AgentBuilder::new(c.completion(xai::GROK_3_MINI))
                    .additional_params(store_false())
            })
            .await
        },
    )
    .await
}
