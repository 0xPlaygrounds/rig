//! Cassette-backed xAI/Grok long-session and tool-contract regression tests.

use anyhow::Result;
use rig::completion::{CompletionRequest, Effort, Message};
use rig::message::{AssistantContent, ToolChoice};
use rig::providers::xai;
use rig::tool::Tool;
use serde_json::json;

use super::support::with_xai_cassette_result;
use crate::matrix::agent_tool_sessions::{ComplexSession, InvocationLog, stream_complex_session};
use crate::smoke_suites::{run_raw_stream_complex_tool_call_deltas, run_tool_choice_contract};
use crate::support::{
    ALPHA_SIGNAL_OUTPUT, AlphaSignal, BetaSignal, TWO_TOOL_STREAM_PREAMBLE,
    assert_contains_all_case_insensitive, assert_nonempty_response, assistant_text_response,
};

pub(super) const SESSION_MODEL: &str = "grok-4.3";
const SESSION_MAX_TOKENS: Option<u64> = None;
const REASONING_MODEL: &str = xai::GROK_3_MINI;

const COMPLEX_SESSION: ComplexSession = ComplexSession {
    preamble: "\
You are a deterministic xAI tool orchestration test harness. Use the tools instead of inventing values. \
For the production-readiness scenario, call exactly one tool at a time in this order: \
1. ping_empty with an empty JSON object. \
2. inspect_manifest with project rig-xai, flags critical=true and retries=2, steps plan weight=1 and verify weight=2, and the exact note from the user. \
3. join_labels with labels [north, beta gamma, quote:\"delta\", slash\\path] and separator |. \
4. escape_echo with the exact escaped text from the user. \
After all tool results are available, answer in one short sentence that includes EMPTY-OK, MANIFEST-OK, LABELS-OK, and ESCAPE-OK.",
    prompt: "\
Run the production-readiness scenario. The manifest note is `line one; line two says \"hello\" and path C:\\rig\\xai`. \
The escaped text is `Line 1\nLine \"2\" with backslash \\ and unicode snowman ☃`.",
    project: "rig-xai",
    note: "line one; line two says \"hello\" and path C:\\rig\\xai",
    escaped_text: "Line 1\nLine \"2\" with backslash \\ and unicode snowman ☃",
    optional_probe: None,
};

fn assert_xai_metadata(response: &rig::completion::CompletionResponse) {
    let raw = &response.raw;
    assert_nonempty_response(raw["id"].as_str().unwrap_or_default());
    assert_nonempty_response(raw["model"].as_str().unwrap_or_default());
    assert_eq!(raw["status"], "completed");
    assert!(raw["usage"].is_object());
    assert_nonempty_response(response.model().expect("model"));
    assert_eq!(
        response.finish_reason(),
        Some(rig::completion::FinishReason::Stop)
    );
    assert!(
        crate::raw_capture::responses::message_item_id(response)
            .is_some_and(|id| id.starts_with("msg_"))
    );
}

crate::matrix::case_matrix! {
    wrapper: with_xai_cassette_result, family: agent_tool_sessions_case;
    # [tokio :: test]
    # [ignore = "stale cassette: the shared session cell sends no `store: false`, so xAI stores its responses and the recorder refuses the re-record"]
    sequential_complex_tool_calls_nonstreaming: ("agent_tool_sessions/sequential_complex_tool_calls_nonstreaming", sequential_complex_tool_calls_nonstreaming);
    # [tokio :: test]
    # [ignore = "stale cassette: the shared session cell sends no `store: false`, so xAI stores its responses and the recorder refuses the re-record"]
    parallel_tool_calls_single_turn_nonstreaming: ("agent_tool_sessions/parallel_tool_calls_single_turn_nonstreaming", parallel_tool_calls_single_turn_nonstreaming);
}

#[tokio::test]
async fn sequential_complex_tool_calls_streaming() -> Result<()> {
    with_xai_cassette_result(
        "agent_tool_sessions/sequential_complex_tool_calls_streaming",
        |client| async move {
            let log = InvocationLog::default();
            let agent = COMPLEX_SESSION
                .equip(
                    rig::AgentBuilder::new(client.completion(SESSION_MODEL)),
                    &log,
                )
                .parallel_tool_calls(false)
                .additional_params(json!({"store": false}))
                .build();
            stream_complex_session(&agent, &COMPLEX_SESSION, &log).await
        },
    )
    .await
}

#[tokio::test]
async fn raw_stream_complex_tool_call_deltas_have_object_arguments() -> Result<()> {
    with_xai_cassette_result(
        "agent_tool_sessions/raw_stream_complex_tool_call_deltas_have_object_arguments",
        |client| async move {
            run_raw_stream_complex_tool_call_deltas(
                client.completion(SESSION_MODEL),
                "rig-xai",
                |req| req.additional_params(json!({ "store": false })),
            )
            .await
        },
    )
    .await
}

#[tokio::test]
async fn long_history_replay_with_tool_result_continuation() -> Result<()> {
    with_xai_cassette_result(
        "agent_tool_sessions/long_history_replay_with_tool_result_continuation",
        |client| async move {
            let tool_name = rig_core::message::ToolName::new(AlphaSignal::NAME).expect("tool name");
            let request = CompletionRequest::new(
                "Answer in one short sentence: what is my favorite color, which label came from the tool, \
                 and which release lane did I choose? Do not call any tools.",
            )
            .preamble("You are concise and should rely on the provided chat history.")
            .message(Message::user("My favorite color is teal. Please remember it."))
            .message(Message::assistant("Noted: your favorite color is teal."))
            .message(Message::user("For this release, use the canary lane."))
            .message(Message::assistant("Understood: the release lane is canary."))
            .message(Message::user("Look up the harbor label with the tool."))
            .message(Message::Assistant(rig_core::message::AssistantMessage::new(vec![
                AssistantContent::tool_call("call_REDACTED_1", tool_name.clone(), json!({})),
            ])))
            .message(Message::tool_result(
                rig_core::message::CallId::from_wire("call_REDACTED_1"),
                tool_name,
                ALPHA_SIGNAL_OUTPUT,
            ))
            .message(Message::assistant("The harbor label is crimson-harbor."))
            .tool(rig::tool::tool_definition(&AlphaSignal))
            .tool_choice(ToolChoice::None)
            .additional_params(json!({ "store": false }));

            let response = client.completion(SESSION_MODEL).call(request).await?;
            let text = assistant_text_response(&response.choice)
                .ok_or_else(|| anyhow::anyhow!("response should include assistant text"))?;
            assert_contains_all_case_insensitive(&text, &["teal", ALPHA_SIGNAL_OUTPUT, "canary"]);
            anyhow::ensure!(
                response.usage.input_tokens.is_some_and(|n| n > 0)
                    && response.usage.output_tokens.is_some_and(|n| n > 0)
            );
            assert_xai_metadata(&response);
            Ok(())
        },
    )
    .await
}

#[tokio::test]
async fn tool_choice_required_specific_and_none() -> Result<()> {
    with_xai_cassette_result(
        "agent_tool_sessions/tool_choice_required_specific_and_none",
        |client| async move {
            run_tool_choice_contract(client.completion(SESSION_MODEL), None, false, |req| {
                req.additional_params(json!({ "store": false }))
            })
            .await
        },
    )
    .await
}

#[tokio::test]
async fn reasoning_effort_preserves_reasoning_content_and_usage() -> Result<()> {
    with_xai_cassette_result(
        "agent_tool_sessions/reasoning_effort_preserves_reasoning_content_and_usage",
        |client| async move {
            let request = CompletionRequest::new(
                "Use concise reasoning to solve: if three probes each verify two cassettes, how many cassette verifications occur? Answer with the number.",
            )
            .preamble("You are a concise reliability engineer.")
            .reasoning(Effort::Low)
            .additional_params(json!({ "reasoning": { "summary": "detailed" }, "store": false }));

            let response = client.completion(REASONING_MODEL).call(request).await?;
            anyhow::ensure!(
                response.raw["output"].as_array().is_some_and(|items| items.iter().any(|i| i["type"] == "reasoning"))
            );
            let raw_rt = response.raw["usage"]["output_tokens_details"]["reasoning_tokens"].as_u64();
            anyhow::ensure!(response.choice.iter().any(|c| matches!(c, AssistantContent::Reasoning(_))));
            anyhow::ensure!(response.usage.reasoning_tokens == raw_rt && raw_rt.is_some_and(|n| n > 0));
            assert_xai_metadata(&response);
            Ok(())
        },
    )
    .await
}

#[tokio::test]
async fn nested_json_schema_response_format_roundtrip() -> Result<()> {
    with_xai_cassette_result(
        "agent_tool_sessions/nested_json_schema_response_format_roundtrip",
        |client| async move {
            let request = CompletionRequest::new(
                "Return the xAI cassette release validation plan with lane canary, risk low, and checks compile=true and replay=true.",
            )
            .preamble("Return only JSON matching the supplied schema.")
            .additional_params(json!({
                "store": false,
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": "xai_release_plan",
                        "strict": true,
                        "schema": {
                            "type": "object",
                            "properties": {
                                "release": {
                                    "type": "object",
                                    "properties": { "lane": { "type": "string" }, "risk": { "type": "string" } },
                                    "required": ["lane", "risk"],
                                    "additionalProperties": false
                                },
                                "checks": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": { "name": { "type": "string" }, "required": { "type": "boolean" } },
                                        "required": ["name", "required"],
                                        "additionalProperties": false
                                    }
                                }
                            },
                            "required": ["release", "checks"],
                            "additionalProperties": false
                        }
                    }
                }
            }));

            let response = client.completion(SESSION_MODEL).call(request).await?;
            let text = assistant_text_response(&response.choice)
                .ok_or_else(|| anyhow::anyhow!("schema response should contain text"))?;
            let plan: serde_json::Value = serde_json::from_str(&text)?;
            anyhow::ensure!(plan["release"]["lane"] == "canary" && plan["release"]["risk"] == "low");
            let checks = plan["checks"].as_array().ok_or_else(|| anyhow::anyhow!("checks array"))?;
            anyhow::ensure!(checks.iter().any(|c| c["name"] == "compile" && c["required"] == true));
            anyhow::ensure!(checks.iter().any(|c| c["name"] == "replay" && c["required"] == true));
            assert_xai_metadata(&response);
            Ok(())
        },
    )
    .await
}
