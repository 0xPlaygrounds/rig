//! ChatGPT Codex Responses API tool-argument shape regression tests.

use rig::completion::{CompletionRequest, ToolDefinition};
use rig::message::AssistantContent;
use serde_json::json;

use super::super::support::with_chatgpt_cassette;
use super::GPT_5_4;
use crate::smoke_suites::run_nested_tool_args_nonstreaming;
use crate::support::{
    REQUIRED_ZERO_ARG_TOOL_PROMPT, collect_raw_stream_observation, zero_arg_tool_definition,
};

#[tokio::test]
async fn zero_argument_tool_call_nonstreaming() {
    with_chatgpt_cassette(
        "codex_tool_args/zero_argument_tool_call_nonstreaming",
        |c| async move {
            let request = CompletionRequest::new(REQUIRED_ZERO_ARG_TOOL_PROMPT)
                .preamble("Follow the tool-calling instructions exactly.")
                .tool(zero_arg_tool_definition("ping"));
            let response = c
                .completion(GPT_5_4)
                .call(request)
                .await
                .expect("zero-arg completion should succeed");
            let tool_call = response
                .choice
                .iter()
                .find_map(|item| match item {
                    AssistantContent::ToolCall(tc) => Some(tc.clone()),
                    _ => None,
                })
                .expect("response should contain the ping tool call");
            assert_eq!(tool_call.function.name, "ping");
            assert_eq!(tool_call.function.arguments_value(), json!({}));
        },
    )
    .await;
}

#[tokio::test]
async fn nested_arguments_roundtrip_nonstreaming() {
    with_chatgpt_cassette(
        "codex_tool_args/nested_arguments_roundtrip_nonstreaming",
        |c| async move {
            run_nested_tool_args_nonstreaming(rig::AgentBuilder::new(c.completion(GPT_5_4))).await;
        },
    )
    .await;
}

#[tokio::test]
async fn unicode_arguments_streaming() {
    with_chatgpt_cassette(
        "codex_tool_args/unicode_arguments_streaming",
        |c| async move {
            let request = CompletionRequest::new(
                "Call the echo tool exactly once with the message argument set to \
             exactly this text: Grüße aus 東京, from the \"naïve café\"!",
            )
            .preamble(
                "You must call the echo tool with the exact text the user provides. \
             Do not translate, reword, or drop any characters."
                    .to_string(),
            )
            .tool(ToolDefinition {
                name: rig_core::message::ToolName::new("echo").expect("tool name"),
                description: "Echo a message back to the user.".to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": { "message": { "type": "string" } },
                    "required": ["message"]
                }),
                annotations: Default::default(),
                strict: None,
                provenance: None,
            });
            let observation = collect_raw_stream_observation(
                c.completion(GPT_5_4)
                    .stream(request)
                    .expect("unicode-args streaming request should start"),
            )
            .await;
            assert!(
                observation.errors.is_empty(),
                "stream errors: {:?}",
                observation.errors
            );
            let tool_call = observation
                .tool_calls
                .iter()
                .find(|tc| tc.function.name == "echo")
                .expect("stream should emit the echo tool call");
            let message = tool_call
                .function
                .arguments
                .get("message")
                .and_then(|v| v.as_str())
                .expect("echo arguments should contain a message string");
            for expected in ["Grüße", "東京", "naïve café"] {
                assert!(
                    message.contains(expected),
                    "missing {expected:?} in {message:?}"
                );
            }
        },
    )
    .await;
}
