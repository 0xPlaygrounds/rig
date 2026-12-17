//! OpenRouter permission-control regression coverage.

use anyhow::Result;

use super::super::{TOOL_MODEL, support::with_openrouter_cassette_result};
use crate::permission_control::{DEFAULT_PREAMBLE, run_prompt_example};

#[tokio::test]
async fn permission_control_prompt_example() -> Result<()> {
    with_openrouter_cassette_result(
        "permission_control/permission_control_prompt_example",
        |c| async move {
            run_prompt_example(
                rig::AgentBuilder::new(c.completion(TOOL_MODEL)),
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
