//! Cassette-backed Mistral long-session and tool-contract regression tests.

use anyhow::Result;
use rig::completion::{CompletionRequest, CompletionResponse, Message};
use rig::message::{AssistantContent, ToolChoice};
use rig::providers::mistral;
use rig::tool::Tool;
use serde_json::json;

use super::support::with_mistral_cassette_result;
use crate::matrix::agent_tool_sessions::{ComplexSession, ProbeNote};
use crate::smoke_suites::{
    assert_chat_raw_response_metadata, run_json_schema_release_plan,
    run_raw_stream_complex_tool_call_deltas, run_tool_choice_contract,
};
use crate::support::{
    ALPHA_SIGNAL_OUTPUT, AlphaSignal, BETA_SIGNAL_OUTPUT, BetaSignal, TWO_TOOL_STREAM_PREAMBLE,
    TWO_TOOL_STREAM_PROMPT, assert_contains_all_case_insensitive,
    assert_two_tool_roundtrip_contract, assistant_text_response, collect_stream_observation,
};

const SESSION_MODEL: &str = mistral::MISTRAL_SMALL;
const SESSION_MAX_TOKENS: Option<u64> = None;
const STRUCTURED_MODEL: &str = mistral::MISTRAL_SMALL;

const COMPLEX_SESSION: ComplexSession = ComplexSession {
    preamble: "\
You are a deterministic Mistral tool orchestration test harness. Use the tools instead of inventing values. \
For the production-readiness scenario, call exactly one tool at a time in this order: \
1. ping_empty with an empty JSON object. \
2. inspect_manifest with project rig-mistral, flags critical=true and retries=2, steps plan weight=1 and verify weight=2, and the exact note from the user. \
3. join_labels with labels [north, beta gamma, quote:\"delta\", slash\\path] and separator |. \
4. optional_nullable_probe with required name sentinel, optional note omitted if possible, and nullable_code null. \
5. escape_echo with the exact escaped text from the user. \
After all tool results are available, answer in one short sentence that includes EMPTY-OK, MANIFEST-OK, LABELS-OK, OPTIONAL-OK, and ESCAPE-OK.",
    prompt: "\
Run the production-readiness scenario. The manifest note is `line one; line two says \"hello\" and path C:\\rig\\mistral`. \
The escaped text is `Line 1\nLine \"2\" with backslash \\ and unicode snowman ☃`.",
    project: "rig-mistral",
    note: "line one; line two says \"hello\" and path C:\\rig\\mistral",
    escaped_text: "Line 1\nLine \"2\" with backslash \\ and unicode snowman ☃",
    optional_probe: Some(ProbeNote::String),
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
    assert_chat_raw_response_metadata(response, true, false);
}

crate::matrix::case_matrix! {
    wrapper: with_mistral_cassette_result, family: agent_tool_sessions_case;
    # [tokio :: test]
    # [ignore = "stale cassette: its request predates item-shaped history, and Mistral rate-limited the re-record"]
    sequential_complex_tool_calls_nonstreaming: ("agent_tool_sessions/sequential_complex_tool_calls_nonstreaming", sequential_complex_tool_calls_nonstreaming);
    # [tokio :: test]
    # [ignore = "stale cassette: its request predates item-shaped history, and Mistral rate-limited the re-record"]
    sequential_complex_tool_calls_streaming: ("agent_tool_sessions/sequential_complex_tool_calls_streaming", sequential_complex_tool_calls_streaming);
    # [tokio :: test]
    # [ignore = "stale cassette: its request predates item-shaped history, and Mistral rate-limited the re-record"]
    parallel_tool_calls_single_turn_nonstreaming: ("agent_tool_sessions/parallel_tool_calls_single_turn_nonstreaming", parallel_tool_calls_single_turn_nonstreaming);
    # [tokio :: test]
    # [ignore = "stale cassette: its request predates item-shaped history, and Mistral rate-limited the re-record"]
    parallel_tool_calls_single_turn_streaming: ("agent_tool_sessions/parallel_tool_calls_single_turn_streaming", parallel_tool_calls_single_turn_streaming);
    # [tokio :: test]
    # [ignore = "stale cassette: its request predates item-shaped history, and Mistral rate-limited the re-record"]
    long_history_replay_with_tool_result_continuation: ("agent_tool_sessions/long_history_replay_with_tool_result_continuation", long_history_replay_with_tool_result_continuation);
}

#[tokio::test]
async fn raw_stream_complex_tool_call_deltas_have_object_arguments() -> Result<()> {
    with_mistral_cassette_result(
        "agent_tool_sessions/raw_stream_complex_tool_call_deltas_have_object_arguments",
        |client| async move {
            run_raw_stream_complex_tool_call_deltas(
                client.completion(SESSION_MODEL),
                "rig-mistral",
                |req| req,
            )
            .await
        },
    )
    .await
}

#[tokio::test]
async fn tool_choice_auto_any_specific_and_none() -> Result<()> {
    with_mistral_cassette_result(
        "agent_tool_sessions/tool_choice_auto_any_specific_and_none",
        |client| async move {
            run_tool_choice_contract(client.completion(SESSION_MODEL), None, true, |req| req).await
        },
    )
    .await
}

#[tokio::test]
async fn json_schema_structured_output_roundtrip() -> Result<()> {
    with_mistral_cassette_result(
        "agent_tool_sessions/json_schema_structured_output_roundtrip",
        |client| async move {
            run_json_schema_release_plan(client.completion(STRUCTURED_MODEL), None, |r| {
                assert_chat_raw_response_metadata(r, true, false)
            })
            .await
        },
    )
    .await
}
