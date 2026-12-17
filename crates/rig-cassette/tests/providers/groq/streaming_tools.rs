//! Groq streaming tools smoke test.

use rig::providers::openai::wire::GROQ;
use rig_test_support::cassette_models::OpenAiModels;

use super::{
    STREAMING_TOOLS_MULTI_MODEL, STREAMING_TOOLS_ORDERED_MODEL, STREAMING_TOOLS_RAW_MODEL,
};
use crate::smoke_suites::{
    run_ordered_tool_agent_stream, run_required_zero_arg_tool_stream, run_tool_followup_stream,
    run_two_tool_agent_stream, run_two_tool_stream,
};

fn groq() -> OpenAiModels {
    OpenAiModels::from_env_for(&GROQ).expect("GROQ_API_KEY should be set")
}

#[tokio::test]
#[ignore = "requires GROQ_API_KEY"]
async fn raw_stream_emits_required_zero_arg_tool_call() {
    run_required_zero_arg_tool_stream(groq().completion(STREAMING_TOOLS_RAW_MODEL), None).await;
}

#[tokio::test]
#[ignore = "requires GROQ_API_KEY"]
async fn raw_stream_surfaces_two_distinct_tool_calls_before_text() {
    run_two_tool_stream(groq().completion(STREAMING_TOOLS_RAW_MODEL), None).await;
}

#[tokio::test]
#[ignore = "requires GROQ_API_KEY"]
async fn streaming_tools_surface_two_distinct_tool_calls_before_final_answer() {
    run_two_tool_agent_stream(groq().completion(STREAMING_TOOLS_MULTI_MODEL)).await;
}

#[tokio::test]
#[ignore = "requires GROQ_API_KEY"]
async fn streaming_tools_emit_tool_call_before_later_text() {
    run_ordered_tool_agent_stream(groq().completion(STREAMING_TOOLS_ORDERED_MODEL)).await;
}

#[tokio::test]
#[ignore = "requires GROQ_API_KEY"]
async fn raw_followup_uses_tool_result_without_new_tool_calls() {
    run_tool_followup_stream(groq().completion(STREAMING_TOOLS_RAW_MODEL), None).await;
}
