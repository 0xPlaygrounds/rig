//! ChatGPT permission-control regression coverage.

use anyhow::Result;

use crate::chatgpt::{LIVE_MODEL, live_client};
use crate::permission_control::{DEFAULT_PREAMBLE, run_prompt_example, run_streaming_example};

#[tokio::test]
#[ignore = "requires ChatGPT credentials or existing OAuth cache"]
async fn permission_control_prompt_example() -> Result<()> {
    run_prompt_example(
        rig::AgentBuilder::new(live_client().await.completion(LIVE_MODEL)),
        DEFAULT_PREAMBLE,
        false,
        2,
        Some(2),
        false,
    )
    .await
}

#[tokio::test]
#[ignore = "requires ChatGPT credentials or existing OAuth cache"]
async fn permission_control_streaming_example() -> Result<()> {
    run_streaming_example(
        rig::AgentBuilder::new(live_client().await.completion(LIVE_MODEL)),
        false,
        Some(2),
    )
    .await
}
