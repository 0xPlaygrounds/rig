//! Cassette-backed Groq long-session and OpenAI-compatible chat regression tests.

use anyhow::Result;
use futures::StreamExt;
use rig::completion::{CompletionRequest, CompletionResponse, Message};
use rig::message::{AssistantContent, ToolChoice};
use rig::streaming::{Item, StreamEvent};
use rig::tool::Tool;
use serde_json::json;

use super::support::with_groq_cassette_result;
use crate::matrix::agent_tool_sessions::{ComplexSession, ProbeNote};
use crate::smoke_suites::{
    assert_chat_raw_response_metadata, run_json_object_release_plan, run_json_schema_release_plan,
    run_raw_stream_complex_tool_call_deltas, run_tool_choice_contract,
};
use crate::support::{
    ALPHA_SIGNAL_OUTPUT, AlphaSignal, BETA_SIGNAL_OUTPUT, BetaSignal, TWO_TOOL_STREAM_PREAMBLE,
    TWO_TOOL_STREAM_PROMPT, assert_contains_all_case_insensitive,
    assert_two_tool_roundtrip_contract, assistant_text_response, collect_stream_observation,
};

const SESSION_MODEL: &str = "qwen/qwen3.8-27b";
const SESSION_MAX_TOKENS: Option<u64> = Some(512);
const JSON_OBJECT_MODEL: &str = "qwen/qwen3.8-27b";
const JSON_SCHEMA_MODEL: &str = "openai/gpt-oss-20b";
const TOOL_CHOICE_NONE_MODEL: &str = "openai/gpt-oss-120b";

const COMPLEX_SESSION: ComplexSession = ComplexSession {
    preamble: "\
You are a deterministic Groq tool orchestration test harness. Use the tools instead of inventing values. \
For the production-readiness scenario, call exactly one tool at a time in this order: \
1. ping_empty with an empty JSON object. \
2. inspect_manifest with project rig-groq, flags critical=true and retries=2, steps plan weight=1 and verify weight=2, and the exact note from the user. \
3. join_labels with labels [north, beta gamma, quote:\"delta\", slash\\path] and separator |. \
4. optional_nullable_probe with required name sentinel, optional note omitted if possible, and nullable_code null. \
5. escape_echo with the exact escaped text from the user. \
After all tool results are available, answer in one short sentence that includes EMPTY-OK, MANIFEST-OK, LABELS-OK, OPTIONAL-OK, and ESCAPE-OK.",
    prompt: "\
Run the production-readiness scenario. The manifest note is `line one; line two says \"hello\" and path C:/rig/groq`. \
The escaped text is `Line 1\nLine \"2\" with colon: ok and unicode snowman ☃`.",
    project: "rig-groq",
    note: "line one; line two says \"hello\" and path C:/rig/groq",
    escaped_text: "Line 1\nLine \"2\" with colon: ok and unicode snowman ☃",
    optional_probe: Some(ProbeNote::Nullable),
};

async fn raw_and_normalized_completion<
    W: rig_core::wire::Wire<Op = rig_core::operation::Completion>,
    T: rig_core::driver::Transport<W>,
>(
    model: &rig_core::driver::Model<W, T>,
    request: CompletionRequest,
) -> Result<((), CompletionResponse)> {
    Ok(((), model.call(request).await?))
}

fn assert_response_metadata(response: &CompletionResponse, _raw: &()) {
    assert_chat_raw_response_metadata(response, false, true);
}

crate::matrix::case_matrix! {
    wrapper: with_groq_cassette_result, family: agent_tool_sessions_case;
    # [tokio :: test]
    sequential_complex_tool_calls_nonstreaming: ("agent_tool_sessions/sequential_complex_tool_calls_nonstreaming", sequential_complex_tool_calls_nonstreaming);
    # [tokio :: test]
    sequential_complex_tool_calls_streaming: ("agent_tool_sessions/sequential_complex_tool_calls_streaming", sequential_complex_tool_calls_streaming);
    # [tokio :: test]
    parallel_tool_calls_single_turn_nonstreaming: ("agent_tool_sessions/parallel_tool_calls_single_turn_nonstreaming", parallel_tool_calls_single_turn_nonstreaming);
    # [tokio :: test]
    parallel_tool_calls_single_turn_streaming: ("agent_tool_sessions/parallel_tool_calls_single_turn_streaming", parallel_tool_calls_single_turn_streaming);
    # [tokio :: test]
    long_history_replay_with_tool_result_continuation: ("agent_tool_sessions/long_history_replay_with_tool_result_continuation", long_history_replay_with_tool_result_continuation);
}

#[tokio::test]
async fn raw_stream_complex_tool_call_deltas_have_object_arguments() -> Result<()> {
    with_groq_cassette_result(
        "agent_tool_sessions/raw_stream_complex_tool_call_deltas_have_object_arguments",
        |client| async move {
            run_raw_stream_complex_tool_call_deltas(
                client.completion(SESSION_MODEL),
                "rig-groq",
                |req| req.max_tokens(SESSION_MAX_TOKENS),
            )
            .await
        },
    )
    .await
}

#[tokio::test]
async fn tool_choice_auto_required_specific_and_none() -> Result<()> {
    with_groq_cassette_result(
        "agent_tool_sessions/tool_choice_auto_required_specific_and_none",
        |client| async move {
            run_tool_choice_contract(
                client.completion(SESSION_MODEL),
                Some(client.completion(TOOL_CHOICE_NONE_MODEL).into()),
                true,
                |req| req.max_tokens(SESSION_MAX_TOKENS),
            )
            .await
        },
    )
    .await
}

#[tokio::test]
async fn json_object_response_format_roundtrip() -> Result<()> {
    with_groq_cassette_result(
        "agent_tool_sessions/json_object_response_format_roundtrip",
        |client| async move {
            run_json_object_release_plan(
                client.completion(JSON_OBJECT_MODEL),
                |req| req.max_tokens(128),
                |r| assert_chat_raw_response_metadata(r, false, true),
            )
            .await
        },
    )
    .await
}

#[tokio::test]
async fn json_schema_structured_output_roundtrip() -> Result<()> {
    with_groq_cassette_result(
        "agent_tool_sessions/json_schema_structured_output_roundtrip",
        |client| async move {
            run_json_schema_release_plan(client.completion(JSON_SCHEMA_MODEL), Some(128), |r| {
                assert_chat_raw_response_metadata(r, false, true)
            })
            .await
        },
    )
    .await
}

#[tokio::test]
async fn low_latency_streaming_text_surfaces_final_usage() -> Result<()> {
    with_groq_cassette_result(
        "agent_tool_sessions/low_latency_streaming_text_surfaces_final_usage",
        |client| async move {
            let model = client.completion(SESSION_MODEL);
            let mut stream = model.stream(
                CompletionRequest::new(
                    "Reply with exactly this comma-separated sequence and no extra words: alpha,beta,gamma,delta,epsilon,zeta,eta,theta",
                )
                .preamble("Stream the requested short sequence exactly.")
                .max_tokens(64),
            )?;
            let mut text_chunks = 0usize;
            while let Some(item) = stream.next().await {
                if matches!(item?, Item::Event(StreamEvent::Text { ref text, .. }) if !text.is_empty()) {
                    text_chunks += 1;
                }
            }
            let usage = stream.finish().await?.usage;
            anyhow::ensure!(text_chunks > 0, "stream should emit text deltas");
            let (i, o) = (usage.input_tokens.unwrap_or(0), usage.output_tokens.unwrap_or(0));
            anyhow::ensure!(i > 0 && o > 0 && usage.total_tokens.unwrap_or(0) >= i + o);
            Ok(())
        },
    )
    .await
}
