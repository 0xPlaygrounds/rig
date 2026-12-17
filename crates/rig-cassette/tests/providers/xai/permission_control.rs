//! xAI permission-control regression coverage.

use anyhow::Result;
use rig::providers::xai;

use super::support::with_xai_cassette_result;
use crate::permission_control::{DEFAULT_PREAMBLE, run_prompt_example, run_streaming_example};
use crate::smoke_suites::store_false;

#[tokio::test]
async fn permission_control_prompt_example() -> Result<()> {
    with_xai_cassette_result(
        "permission_control/permission_control_prompt_example",
        |c| async move {
            run_prompt_example(
                rig::AgentBuilder::new(c.completion(xai::GROK_4)).additional_params(store_false()),
                DEFAULT_PREAMBLE,
                false,
                2,
                Some(2),
                false,
            )
            .await
        },
    )
    .await
}

#[tokio::test]
async fn permission_control_streaming_example() -> Result<()> {
    with_xai_cassette_result(
        "permission_control/permission_control_streaming_example",
        |c| async move {
            run_streaming_example(
                rig::AgentBuilder::new(c.completion(xai::GROK_4)).additional_params(store_false()),
                false,
                Some(2),
            )
            .await
        },
    )
    .await
}
