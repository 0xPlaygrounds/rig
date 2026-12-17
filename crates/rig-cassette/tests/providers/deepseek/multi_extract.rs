//! DeepSeek multi-extract regression coverage.

use anyhow::Result;
use rig::providers::deepseek;

use super::support::with_deepseek_cassette_result;
use crate::cassettes::CassetteSpec;
use crate::smoke_suites::{MULTI_EXTRACT_MODERN_INPUTS, run_multi_extract_basic};

#[tokio::test]
async fn batch_multi_extract_chain() -> Result<()> {
    with_deepseek_cassette_result(
        CassetteSpec::new("multi_extract/batch_multi_extract_chain").unordered(),
        |c| async move {
            run_multi_extract_basic(
                std::array::from_fn(|_| {
                    rig::AgentBuilder::new(c.completion(deepseek::DEEPSEEK_V4_FLASH))
                }),
                MULTI_EXTRACT_MODERN_INPUTS,
            )
            .await
        },
    )
    .await
}
