//! Canonical streaming-grammar coverage for Ollama's native chat wire,
//! asserted through the *normalized* path: the aggregated
//! [`Streamed::finish`](rig::streaming::Streamed::finish) response, the terminal `CompletionResponse`
//! record, usage, and finish reason — real recorded wire traffic, not
//! synthetic chunks.
//!
//! Re-record with (local Ollama daemon with `qwen3:4b` pulled, no key needed):
//! `RIG_PROVIDER_TEST_MODE=record cargo test -p rig-cassette --all-features --test integration ollama::cassette::streaming_grammar -- --test-threads=1`
//!
//! Modern Ollama daemons issue tool-call ids (`"id":"call_..."`); rig reads
//! them as the durable id and falls back to a minted `tool-{index}` identity
//! only when a daemon omits them (the id-less mint stays pinned by the
//! synthetic `id_less_parallel_tool_calls_assemble_distinct_on_the_chat_wire`
//! corpus scenario). What these recordings pin against real traffic is the
//! property that matters downstream: parallel calls stay distinct — by
//! daemon id and by structure — and assemble with uncorrupted arguments.

use rig::completion::{CompletionRequest, FinishReason};
use rig::message::AssistantContent;

use super::super::support::with_ollama_cassette;
use crate::provider_support::{assert_terminal_usage as assert_terminal, drain_stream};
use crate::support::{AlphaSignal, ORDERED_TOOL_STREAM_PREAMBLE, ORDERED_TOOL_STREAM_PROMPT};

const MODEL: &str = "qwen3:4b";

/// Thinking and a tool call in ONE stream (thinking is the daemon's default
/// for this model): the reasoning part
/// and the tool call survive aggregation as discrete siblings.
#[tokio::test]
async fn thinking_and_tool_call_in_one_stream() {
    with_ollama_cassette(
        "streaming_grammar/thinking_and_tool_call",
        |client| async move {
            let model = client.completion(MODEL);
            let request = CompletionRequest::new(ORDERED_TOOL_STREAM_PROMPT)
                .preamble(ORDERED_TOOL_STREAM_PREAMBLE.to_string())
                .tool(rig::tool::tool_definition(&AlphaSignal));
            let run = drain_stream(model.stream(request).expect("stream should start")).await;

            assert_terminal(&run, FinishReason::ToolCalls);
            assert!(
                !run.reasoning_delta.is_empty() || !run.reasoning_blocks.is_empty(),
                "a thinking model should surface reasoning on the stream"
            );
            let streamed = run
                .tool_calls
                .iter()
                .find(|call| call.function.name == "lookup_harbor_label")
                .expect("stream should yield the lookup_harbor_label call");
            // Discrete parts: reasoning and the tool call live side-by-side.
            assert!(
                run.choice
                    .iter()
                    .any(|content| matches!(content, AssistantContent::Reasoning(_))),
                "aggregated choice should keep the reasoning part, got {:?}",
                run.choice
            );
            let aggregated = run
                .choice
                .iter()
                .find_map(|content| match content {
                    AssistantContent::ToolCall(call)
                        if call.function.name == "lookup_harbor_label" =>
                    {
                        Some(call)
                    }
                    _ => None,
                })
                .expect("aggregated choice should keep the tool call");
            assert_eq!(aggregated.id, streamed.id, "id should aggregate unchanged");
            // Modern Ollama daemons issue a call id (`"id":"call_..."`);
            // rig records it as the provider id and adopts it as the
            // durable id instead of discarding it.
            let provider = streamed
                .id
                .provider()
                .expect("the daemon-issued call id must be preserved");
            assert_eq!(
                streamed.id.provider().map(|provider| provider.as_str()),
                Some(provider.as_str()),
                "the durable id adopts the daemon's call id"
            );
        },
    )
    .await;
}
