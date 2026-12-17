//! DeepSeek streaming tools smoke test.

use rig::completion::{GenerationOptions, Reasoning};
use rig::providers::deepseek::DEEPSEEK_V4_FLASH;

use super::support::with_deepseek_cassette;
use crate::smoke_suites::{
    run_required_zero_arg_tool_stream, run_tool_followup_stream, run_two_tool_stream,
};

fn non_thinking() -> GenerationOptions {
    GenerationOptions::default().reasoning(Reasoning::Off)
}

#[tokio::test]
async fn raw_stream_emits_required_zero_arg_tool_call() {
    with_deepseek_cassette(
        "streaming_tools/raw_stream_emits_required_zero_arg_tool_call",
        |c| async move {
            run_required_zero_arg_tool_stream(
                c.completion(DEEPSEEK_V4_FLASH),
                Some(non_thinking()),
            )
            .await;
        },
    )
    .await;
}

#[tokio::test]
#[ignore = "deepseek-v4-flash now streams text before its tool calls, even for the original request bytes (3 live attempts, 2026-10-03)"]
async fn raw_stream_surfaces_two_distinct_tool_calls_before_text() {
    with_deepseek_cassette(
        "streaming_tools/raw_stream_surfaces_two_distinct_tool_calls_before_text",
        |c| async move {
            run_two_tool_stream(c.completion(DEEPSEEK_V4_FLASH), Some(non_thinking())).await;
        },
    )
    .await;
}

#[tokio::test]
async fn raw_followup_uses_tool_result_without_new_tool_calls() {
    with_deepseek_cassette(
        "streaming_tools/raw_followup_uses_tool_result_without_new_tool_calls",
        |c| async move {
            run_tool_followup_stream(c.completion(DEEPSEEK_V4_FLASH), Some(non_thinking())).await;
        },
    )
    .await;
}
