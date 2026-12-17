//! OpenAI Responses API `tool_choice` regression tests.

use rig::providers::openai;

use super::super::support::with_openai_cassette;
use crate::smoke_suites::run_specific_multiple_functions_allowed_tools;

#[tokio::test]
async fn specific_multiple_functions_use_allowed_tools() {
    with_openai_cassette(
        "responses_tool_choice/specific_multiple_functions_use_allowed_tools",
        |client| async move {
            run_specific_multiple_functions_allowed_tools(client.openai.completion(openai::GPT_4O))
                .await;
        },
    )
    .await;
}
