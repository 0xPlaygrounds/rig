//! OpenAI multi-extract regression coverage.

use anyhow::Result;
use rig::providers::openai;

use super::super::support::with_openai_cassette_result;
use crate::cassettes::CassetteSpec;
use crate::smoke_suites::{MULTI_EXTRACT_CLASSIC_INPUTS, run_multi_extract_basic};

#[tokio::test]
async fn batch_multi_extract_chain() -> Result<()> {
    with_openai_cassette_result(
        CassetteSpec::new("multi_extract/batch_multi_extract_chain").unordered(),
        |c| async move {
            run_multi_extract_basic(
                std::array::from_fn(|_| {
                    rig::AgentBuilder::new(c.openai.completion(openai::GPT_4O_MINI))
                }),
                MULTI_EXTRACT_CLASSIC_INPUTS,
            )
            .await
        },
    )
    .await
}
