//! ChatGPT/Codex Responses backend `tool_choice` regression tests.

use rig::completion::CompletionRequest;
use rig::message::{AssistantContent, ToolChoice};
use rig::tool::Tool;

use super::super::support::with_chatgpt_cassette;
use super::GPT_5_4;
use crate::smoke_suites::run_specific_multiple_functions_allowed_tools;
use crate::support::{Adder, Subtract, TOOLS_PREAMBLE};

#[tokio::test]
async fn specific_single_function_targets_named_tool() {
    with_chatgpt_cassette(
        "codex_tool_choice/specific_single_function_targets_named_tool",
        |client| async move {
            let request = CompletionRequest::new("Compute 9 minus 4 using a tool.")
                .preamble(TOOLS_PREAMBLE.to_string())
                .tool(rig::tool::tool_definition(&Adder))
                .tool(rig::tool::tool_definition(&Subtract))
                .tool_choice(ToolChoice::Specific {
                    function_names: vec![rig_core::tool::tool_name::<Subtract>()],
                });
            let response = client
                .completion(GPT_5_4)
                .call(request)
                .await
                .expect("completion");
            let tool_call = response
                .choice
                .iter()
                .find_map(|c| match c {
                    AssistantContent::ToolCall(tc) => Some(tc),
                    _ => None,
                })
                .expect("specific tool choice must produce a tool call");
            assert_eq!(tool_call.function.name, Subtract::NAME);
            assert_eq!(
                tool_call
                    .function
                    .arguments
                    .get("x")
                    .and_then(serde_json::Value::as_f64),
                Some(9.0)
            );
            assert_eq!(
                tool_call
                    .function
                    .arguments
                    .get("y")
                    .and_then(serde_json::Value::as_f64),
                Some(4.0)
            );
        },
    )
    .await;
}

#[tokio::test]
async fn specific_multiple_functions_use_allowed_tools() {
    with_chatgpt_cassette(
        "codex_tool_choice/specific_multiple_functions_use_allowed_tools",
        |client| async move {
            run_specific_multiple_functions_allowed_tools(client.completion(GPT_5_4)).await;
        },
    )
    .await;
}
