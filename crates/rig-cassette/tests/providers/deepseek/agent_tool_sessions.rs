//! Cassette-backed DeepSeek long-session and tool-contract regression tests.

use anyhow::Result;
use rig::completion::{CompletionRequest, GenerationOptions, Reasoning};
use rig::message::AssistantContent;
use rig::providers::deepseek;
use serde_json::json;

use super::support::with_deepseek_cassette_result;
use crate::matrix::agent_tool_sessions::{
    ComplexSession, InvocationLog, chat_parallel_signals, stream_complex_session,
};
use crate::smoke_suites::{
    assert_chat_raw_response_metadata, run_json_object_release_plan, run_tool_choice_contract,
};
use crate::support::{
    AlphaSignal, BetaSignal, TWO_TOOL_STREAM_PREAMBLE, collect_raw_stream_observation,
};

pub(super) const SESSION_MODEL: &str = deepseek::DEEPSEEK_V4_FLASH;

pub(super) fn non_thinking() -> GenerationOptions {
    GenerationOptions::default().reasoning(Reasoning::Off)
}

fn thinking_params() -> serde_json::Value {
    json!({ "thinking": { "type": "enabled" } })
}

const COMPLEX_SESSION: ComplexSession = ComplexSession {
    preamble: "\
You are a deterministic DeepSeek tool orchestration test harness. Use the tools instead of inventing values. \
For the production-readiness scenario, call exactly one tool at a time in this order: \
1. ping_empty with an empty JSON object. \
2. inspect_manifest with project rig-deepseek, flags critical=true and retries=2, steps plan weight=1 and verify weight=2, and the exact note from the user. \
3. join_labels with labels [north, beta gamma, quote:\"delta\", slash\\path] and separator |. \
4. escape_echo with the exact escaped text from the user. \
After all tool results are available, answer in one short sentence that includes EMPTY-OK, MANIFEST-OK, LABELS-OK, and ESCAPE-OK.",
    prompt: "\
Run the production-readiness scenario. The manifest note is `line one; line two says \"hello\" and path C:\\rig\\deepseek`. \
The escaped text is `Line 1\nLine \"2\" with backslash \\ and unicode snowman ☃`.",
    project: "rig-deepseek",
    note: "line one; line two says \"hello\" and path C:\\rig\\deepseek",
    escaped_text: "Line 1\nLine \"2\" with backslash \\ and unicode snowman ☃",
    optional_probe: None,
};

#[tokio::test]
async fn sequential_complex_tool_calls_streaming() -> Result<()> {
    with_deepseek_cassette_result(
        "agent_tool_sessions/sequential_complex_tool_calls_streaming",
        |client| async move {
            let log = InvocationLog::default();
            let agent = COMPLEX_SESSION
                .equip(
                    rig::AgentBuilder::new(client.completion(SESSION_MODEL)),
                    &log,
                )
                .options(non_thinking())
                .additional_params(json!({"parallel_tool_calls": false}))
                .build();
            stream_complex_session(&agent, &COMPLEX_SESSION, &log).await
        },
    )
    .await
}

#[tokio::test]
async fn parallel_tool_calls_single_turn_nonstreaming() -> Result<()> {
    with_deepseek_cassette_result(
        "agent_tool_sessions/parallel_tool_calls_single_turn_nonstreaming",
        |client| async move {
            let agent = rig::AgentBuilder::new(client.completion(SESSION_MODEL))
                .preamble(TWO_TOOL_STREAM_PREAMBLE)
                .tool(AlphaSignal)
                .tool(BetaSignal)
                .options(non_thinking())
                .additional_params(json!({"parallel_tool_calls": true}))
                .max_turns(5)
                .build();
            chat_parallel_signals(&agent).await
        },
    )
    .await
}

#[tokio::test]
async fn tool_choice_required_specific_and_none() -> Result<()> {
    with_deepseek_cassette_result(
        "agent_tool_sessions/tool_choice_required_specific_and_none",
        |client| async move {
            run_tool_choice_contract(client.completion(SESSION_MODEL), None, false, |req| {
                req.options(non_thinking())
            })
            .await
        },
    )
    .await
}

#[tokio::test]
async fn reasoning_enabled_preserves_reasoning_content_deltas_and_usage() -> Result<()> {
    with_deepseek_cassette_result(
        "agent_tool_sessions/reasoning_enabled_preserves_reasoning_content_deltas_and_usage",
        |client| async move {
            let model = client.completion(SESSION_MODEL);
            let request = CompletionRequest::new(
                "Use concise reasoning to solve: if three probes each verify two cassettes, how many cassette verifications occur? Answer with the number.",
            )
            .preamble("You are a concise reliability engineer.")
            .additional_params(thinking_params());
            let response = model.call(request).await?;
            anyhow::ensure!(
                response.choice.iter().any(|c| matches!(c, AssistantContent::Reasoning(_))),
                "DeepSeek reasoning response should preserve reasoning_content separately"
            );
            anyhow::ensure!(response.usage.reasoning_tokens.is_some_and(|n| n > 0));
            let raw_rt = response.raw["usage"]["completion_tokens_details"]["reasoning_tokens"].as_u64();
            anyhow::ensure!(response.usage.reasoning_tokens == raw_rt && raw_rt.is_some_and(|n| n > 0));
            assert_chat_raw_response_metadata(&response, false, false);

            let stream_req = CompletionRequest::new("Briefly solve 2 + 2, then answer with the number.")
                .additional_params(thinking_params());
            let obs = collect_raw_stream_observation(model.stream(stream_req)?).await;
            let first_r = obs.events.iter().position(|e| *e == "reasoning_delta").ok_or_else(|| anyhow::anyhow!("expected reasoning delta"))?;
            let first_t = obs.events.iter().position(|e| *e == "text").ok_or_else(|| anyhow::anyhow!("expected text after reasoning"))?;
            anyhow::ensure!(first_r < first_t, "reasoning deltas should precede final answer text: {:?}", obs.events);
            Ok(())
        },
    )
    .await
}

#[tokio::test]
async fn json_object_response_format_roundtrip() -> Result<()> {
    with_deepseek_cassette_result(
        "agent_tool_sessions/json_object_response_format_roundtrip",
        |client| async move {
            run_json_object_release_plan(
                client.completion(SESSION_MODEL),
                |req| req.options(non_thinking()),
                |response| assert_chat_raw_response_metadata(response, false, false),
            )
            .await
        },
    )
    .await
}
