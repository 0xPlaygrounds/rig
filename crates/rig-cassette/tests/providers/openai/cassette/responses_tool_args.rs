//! OpenAI Responses API tool-argument shape regression tests.

use rig::providers::openai;

use super::super::support::with_openai_cassette;
use crate::smoke_suites::run_nested_tool_args_nonstreaming;

#[tokio::test]
async fn nested_arguments_roundtrip_nonstreaming() {
    with_openai_cassette(
        "responses_tool_args/nested_arguments_roundtrip_nonstreaming",
        |c| async move {
            run_nested_tool_args_nonstreaming(rig::AgentBuilder::new(
                c.openai.completion(openai::GPT_4O),
            ))
            .await;
        },
    )
    .await;
}
