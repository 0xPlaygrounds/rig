//! Copilot streaming tools coverage.

use crate::copilot::{LIVE_MODEL, with_copilot_cassette};
use crate::smoke_suites::{
    run_example_streaming_with_tools, run_required_zero_arg_tool_stream, run_tool_followup_stream,
};

#[tokio::test]
async fn example_streaming_with_tools() {
    with_copilot_cassette(
        "streaming_tools/example_streaming_with_tools",
        |c| async move {
            run_example_streaming_with_tools(c.completion(LIVE_MODEL), Some(2), None).await;
        },
    )
    .await;
}

#[tokio::test]
async fn raw_stream_emits_required_zero_arg_tool_call() {
    with_copilot_cassette(
        "streaming_tools/raw_stream_emits_required_zero_arg_tool_call",
        |c| async move {
            run_required_zero_arg_tool_stream(c.completion(LIVE_MODEL), None).await;
        },
    )
    .await;
}

#[tokio::test]
async fn raw_followup_uses_tool_result_without_new_tool_calls() {
    with_copilot_cassette(
        "streaming_tools/raw_followup_uses_tool_result_without_new_tool_calls",
        |c| async move {
            run_tool_followup_stream(c.completion(LIVE_MODEL), None).await;
        },
    )
    .await;
}
