//! llama.cpp streaming tool round-trips through the shared OpenAI path.

use super::super::cassette_support::*;
use crate::smoke_suites::{
    run_example_streaming_with_tools, run_required_zero_arg_tool_stream, run_tool_followup_stream,
};

#[tokio::test]
async fn example_streaming_with_tools() {
    with_llamacpp_cassette(
        "streaming_tools/example_streaming_with_tools",
        |c| async move {
            run_example_streaming_with_tools(c.completion(CASSETTE_MODEL), None, Some(4)).await;
        },
    )
    .await;
}

#[tokio::test]
async fn raw_stream_emits_required_zero_arg_tool_call() {
    with_llamacpp_cassette(
        "streaming_tools/raw_stream_emits_required_zero_arg_tool_call",
        |c| async move {
            run_required_zero_arg_tool_stream(c.completion(CASSETTE_MODEL), None).await;
        },
    )
    .await;
}

#[tokio::test]
async fn raw_followup_uses_tool_result_without_new_tool_calls() {
    with_llamacpp_cassette(
        "streaming_tools/raw_followup_uses_tool_result_without_new_tool_calls",
        |c| async move {
            run_tool_followup_stream(c.completion(CASSETTE_MODEL), None).await;
        },
    )
    .await;
}
