//! Canonical streaming-grammar coverage for the OpenAI **chat-completions**
//! wire (the compat family's canonical wire), asserted through the
//! *normalized* path: the aggregated `choice` from `Streamed::finish`,
//! the terminal `CompletionResponse` record, usage, IDs, and finish reason — real
//! recorded wire traffic, not synthetic chunks.
//!
//! Re-record with:
//! `RIG_PROVIDER_TEST_MODE=record OPENAI_API_KEY=... cargo test -p rig-cassette --all-features --test integration openai::cassette::streaming_grammar_chat -- --test-threads=1`
//!
//! Cassette IDs are scrub placeholders (`call_`/`chatcmpl-` prefixes are
//! preserved); assertions derive expected IDs from the recorded turn and never
//! mint literal IDs.

use rig::completion::FinishReason;
use rig::providers::openai;

use super::super::support::with_openai_completions_cassette;
use crate::support::{AlphaSignal, BetaSignal, TWO_TOOL_STREAM_PREAMBLE, TWO_TOOL_STREAM_PROMPT};
use rig::completion::CompletionRequest;

use crate::provider_support::{
    aggregated_text, aggregated_tool_calls, assert_terminal_usage as assert_terminal, drain_stream,
};

/// Parallel tool calls on the chat wire: both indexed calls survive into the
/// aggregated choice as distinct parts with distinct wire ids and uncorrupted
/// arguments (the item-0 identity contract on the compat family's canonical
/// wire, here with real `call_*` ids).
#[tokio::test]
async fn parallel_tool_calls_stay_distinct() {
    with_openai_completions_cassette(
        "streaming_grammar_chat/parallel_tool_calls",
        |client| async move {
            let model = client.chat(openai::GPT_4O);
            let request = CompletionRequest::new(TWO_TOOL_STREAM_PROMPT)
                .preamble(TWO_TOOL_STREAM_PREAMBLE.to_string())
                .tool(rig::tool::tool_definition(&AlphaSignal))
                .tool(rig::tool::tool_definition(&BetaSignal))
                .parallel_tool_calls(true);
            let run = drain_stream(model.stream(request).expect("stream should start")).await;

            assert_terminal(&run, FinishReason::ToolCalls);
            let aggregated = aggregated_tool_calls(&run.choice);
            for name in ["lookup_harbor_label", "lookup_orchard_label"] {
                let streamed = run
                    .tool_calls
                    .iter()
                    .find(|call| call.function.name == name)
                    .unwrap_or_else(|| panic!("stream should yield a {name} call"));
                let aggregated_call = aggregated
                    .iter()
                    .find(|call| call.function.name == name)
                    .unwrap_or_else(|| panic!("aggregated choice should keep the {name} call"));
                // IDs derived from the recorded turn, never minted literally.
                assert_eq!(
                    aggregated_call.id, streamed.id,
                    "{name} id should aggregate"
                );
                assert!(
                    streamed.id.provider().is_some(),
                    "{name} should carry the wire-issued call id"
                );
                assert!(
                    streamed.function.invalid_arguments.is_none(),
                    "{name} arguments must assemble into an object, got {:?}",
                    streamed.function.arguments
                );
            }
            assert_eq!(
                aggregated.len(),
                2,
                "aggregated choice should contain exactly the two parallel calls"
            );
            assert_ne!(
                aggregated[0].id, aggregated[1].id,
                "parallel calls must keep distinct identities"
            );
        },
    )
    .await;
}

/// `logprobs`-bearing chunks: the wire attaches per-token fields Rig does not
/// model. Forward-compat contract — unknown fields are ignored, the stream
/// completes normally, and the aggregation is unaffected.
#[tokio::test]
async fn logprobs_chunks_are_forward_compatible() {
    with_openai_completions_cassette(
        "streaming_grammar_chat/logprobs_chunks",
        |client| async move {
            let model = client.chat(openai::GPT_4O);
            let request = CompletionRequest::new("Reply with one short sentence about tides.")
                .opt(rig::providers::openai::extension::LOGPROBS, true)
                .opt(rig::providers::openai::extension::chat::TOP_LOGPROBS, 2);
            let run = drain_stream(model.stream(request).expect("stream should start")).await;

            assert_terminal(&run, FinishReason::Stop);
            assert!(!run.text.trim().is_empty(), "turn should produce text");
            assert_eq!(
                aggregated_text(&run.choice),
                run.text,
                "logprobs-bearing chunks must not disturb text aggregation"
            );
        },
    )
    .await;
}

/// Long multi-chunk text stream (buffer/ordering soak): many text deltas, all
/// preserved in order into one aggregated text part.
#[tokio::test]
async fn long_text_stream_preserves_order() {
    with_openai_completions_cassette(
        "streaming_grammar_chat/long_text_stream",
        |client| async move {
            let model = client.chat(openai::GPT_4O);
            let request = CompletionRequest::new(
                "Write a numbered list of exactly 12 one-line facts about rivers. \
                     Number them 1. through 12.",
            )
            .max_tokens(400);
            let run = drain_stream(model.stream(request).expect("stream should start")).await;

            assert_terminal(&run, FinishReason::Stop);
            assert!(
                run.text_chunks > 10,
                "soak turn should stream many text chunks, got {}",
                run.text_chunks
            );
            assert_eq!(
                aggregated_text(&run.choice),
                run.text,
                "aggregated text must be exactly the ordered streamed deltas"
            );
            // Ordering probe on the wire content itself: the numbered items
            // must appear in ascending order in the aggregated text.
            let mut last_index = 0;
            for number in 1..=12 {
                let needle = format!("{number}.");
                let position = run.text[last_index..].find(&needle).map_or_else(
                    || {
                        panic!(
                            "list item {number} missing or out of order in {:?}",
                            run.text
                        )
                    },
                    |offset| last_index + offset,
                );
                last_index = position;
            }
        },
    )
    .await;
}
