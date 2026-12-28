//! ChatGPT multi-extract regression coverage.

use anyhow::Result;

use crate::chatgpt::{LIVE_MODEL, live_client};
use crate::smoke_suites::{MULTI_EXTRACT_CLASSIC_INPUTS, run_multi_extract_basic};

#[tokio::test]
#[ignore = "requires ChatGPT credentials or existing OAuth cache"]
async fn batch_multi_extract_chain() -> Result<()> {
    let c = live_client().await;
    run_multi_extract_basic(
        std::array::from_fn(|_| rig::AgentBuilder::new(c.completion(LIVE_MODEL))),
        MULTI_EXTRACT_CLASSIC_INPUTS,
    )
    .await
}
