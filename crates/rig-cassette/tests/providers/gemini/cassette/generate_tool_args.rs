//! Gemini GenerateContent API tool-argument shape regression tests.

use rig::completion::{CompletionRequest, ToolDefinition};
use rig::message::AssistantContent;
use rig::providers::gemini;
use rig::tool::Tool;
use serde_json::json;

use super::super::support::with_gemini_cassette;
use crate::smoke_suites::{
    NESTED_ARGS_PREAMBLE, NESTED_ARGS_PROMPT, PlanTrip, assert_expected_plan_trip_arguments,
    run_nested_tool_args_nonstreaming,
};
use crate::support::collect_raw_stream_observation;

#[tokio::test]
async fn nested_arguments_roundtrip_nonstreaming() {
    with_gemini_cassette(
        "generate_tool_args/nested_arguments_roundtrip_nonstreaming",
        |c| async move {
            run_nested_tool_args_nonstreaming(
                rig::AgentBuilder::new(c.completion(gemini::completion::GEMINI_2_5_FLASH))
                    .temperature(0.0),
            )
            .await;
        },
    )
    .await;
}

#[tokio::test]
async fn nested_arguments_streaming() {
    with_gemini_cassette(
        "generate_tool_args/nested_arguments_streaming",
        |c| async move {
            let request = CompletionRequest::new(NESTED_ARGS_PROMPT)
                .preamble(NESTED_ARGS_PREAMBLE.to_string())
                .temperature(0.0)
                .tool(rig::tool::tool_definition(&PlanTrip));
            let observation = collect_raw_stream_observation(
                c.completion(gemini::completion::GEMINI_2_5_FLASH)
                    .stream(request)
                    .expect("nested-args streaming request should start"),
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
                .find(|tc| tc.function.name == PlanTrip::NAME)
                .expect("stream should emit the plan_trip tool call");
            assert_expected_plan_trip_arguments(&tool_call.function.arguments_value());
        },
    )
    .await;
}

#[tokio::test]
async fn optional_nullable_argument_omitted_when_not_requested() {
    with_gemini_cassette(
        "generate_tool_args/optional_nullable_argument_omitted_when_not_requested",
        |c| async move {
            let request = CompletionRequest::new(
                "Log an event named \"deploy\" using the log_event tool. \
                 Do not attach a note.",
            )
            .preamble(
                "Use the log_event tool for every logging request. Only fill optional \
                 arguments when the user explicitly provides them."
                    .to_string(),
            )
            .temperature(0.0)
            .tool(ToolDefinition {
                name: rig_core::message::ToolName::new("log_event").expect("tool name"),
                description: "Record an event with an optional free-form note.".to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "name": { "type": "string" },
                        "note": {
                            "type": "string",
                            "nullable": true,
                            "description": "Optional note; omit when the user gives none."
                        }
                    },
                    "required": ["name"]
                }),
                annotations: Default::default(),
                strict: None,
                provenance: None,
            });
            let response = c
                .completion(gemini::completion::GEMINI_2_5_FLASH)
                .call(request)
                .await
                .expect("optional-arg completion should succeed");
            let tool_call = response
                .choice
                .iter()
                .find_map(|item| match item {
                    AssistantContent::ToolCall(tc) => Some(tc.clone()),
                    _ => None,
                })
                .expect("response should contain the log_event tool call");
            assert_eq!(tool_call.function.name, "log_event");
            assert_eq!(
                tool_call
                    .function
                    .arguments
                    .get("name")
                    .and_then(|v| v.as_str()),
                Some("deploy")
            );
            let note = tool_call.function.arguments.get("note");
            assert!(note.is_none() || note.is_some_and(serde_json::Value::is_null));
        },
    )
    .await;
}
