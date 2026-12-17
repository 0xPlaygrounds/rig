//! Copilot permission-control regression coverage.

use anyhow::Result;

use crate::copilot::{LIVE_LIGHT_MODEL, live_client, with_copilot_cassette_result};
use crate::permission_control::{DEFAULT_PREAMBLE, run_prompt_example, run_streaming_example};

#[tokio::test]
async fn permission_control_prompt_example() -> Result<()> {
    with_copilot_cassette_result(
        "permission_control/permission_control_prompt_example",
        |c| async move {
            run_prompt_example(
                rig::AgentBuilder::new(c.completion(LIVE_LIGHT_MODEL)),
                DEFAULT_PREAMBLE,
                false,
                2,
                None,
                false,
            )
            .await
        },
    )
    .await
}

#[tokio::test]
#[ignore = "requires Copilot credentials or existing OAuth cache"]
async fn permission_control_streaming_example() -> Result<()> {
    run_streaming_example(
        rig::AgentBuilder::new(live_client().await.completion(LIVE_LIGHT_MODEL)),
        false,
        None,
    )
    .await
}
