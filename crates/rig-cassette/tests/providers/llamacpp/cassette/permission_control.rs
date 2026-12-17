use anyhow::Result;

use super::super::cassette_support::*;
use crate::permission_control::{DEFAULT_PREAMBLE, run_prompt_example};

#[tokio::test]
async fn permission_control_prompt_example() -> Result<()> {
    with_llamacpp_cassette_result(
        "permission_control/permission_control_prompt_example",
        |c| async move {
            run_prompt_example(
                rig::AgentBuilder::new(c.completion(CASSETTE_MODEL)),
                DEFAULT_PREAMBLE,
                false,
                1,
                None,
                true,
            )
            .await
        },
    )
    .await
}
