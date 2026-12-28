//! Model-turn termination metadata against llama.cpp: [`streaming_truncated_turn_reports_length_and_cap`].

use rig::completion::FinishReason;

use super::super::cassette_support::*;
use crate::smoke_suites::assert_recorded_wire_finish_reason;
use crate::support::{TurnTerminationProbe, collect_stream_final_response};

const TINY_CAP: u64 = 24;
const TRUNCATING_PROMPT: &str = "/no_think Write two sentences about maple trees.";
const CONCISE_PREAMBLE: &str = "You are a concise assistant. Answer directly in plain text.";

#[tokio::test]
async fn streaming_truncated_turn_reports_length_and_cap() {
    let probe = TurnTerminationProbe::default();
    let observed = probe.clone();
    with_llamacpp_competent_cassette(
        "turn_termination_matrix/streaming_truncated_turn",
        |client| async move {
            let agent = rig::AgentBuilder::new(client.completion(CASSETTE_MODEL))
                .preamble(CONCISE_PREAMBLE)
                .temperature(0.0)
                .max_tokens(TINY_CAP)
                .build();
            let mut stream = agent.prompt(TRUNCATING_PROMPT).add_hook(probe).stream();
            let _ = collect_stream_final_response(&mut stream).await;
        },
    )
    .await;
    assert_eq!(observed.first_reason(), Some(FinishReason::Length));
    assert_eq!(observed.first_max_tokens(), Some(TINY_CAP));
    assert_recorded_wire_finish_reason(
        "llamacpp",
        "turn_termination_matrix/streaming_truncated_turn",
        "length",
    );
}
